"""
生成時の音楽的ステアリング (再学習なしの制御).

小さな音楽モデルには2つの弱点がある:
  (1) 調が濁る          … 調から外れた音を出してしまう
  (2) 構造が育たない    … 繰り返しや盛り上がりが生まれず、だらだら続く

そこで学習をやり直すのではなく「生成の各ステップで確率を書き換える」ことで
音楽理論を後付けする。本モジュールは3つの介入を提供する:

  A. 調性の制約 (scale)
     指定した調のスケール外の音にペナルティを与える。
     strength=1.0 なら完全禁止、0.6 くらいなら経過音として時々使われる。

  B. 緊張度カーブ (tension)
     曲全体にわたる「盛り上がりの設計図」を与える。
     モデルが出力する制御トークン(密度・音域)を、カーブが指す値に
     強制的に書き換える。さらに強さ(ベロシティ)や不協和の許容度も動かす。
     -> 「静かに始まり、中盤で最高潮、最後に鎮まる」といった構成を作れる。

  C. 構造バイアス (structure)
     N小節前の「同じ拍」で鳴っていた音に少しボーナスを与える。
     これにより主題が反復・変奏され、曲としてのまとまりが出る。

いずれも GPT.generate(logit_fn=...) に渡すフックとして実装されている。
"""
from __future__ import annotations

import math

import numpy as np
import torch

from src.tokenizer import (
    BAR_ID, CHUNK_BARS, DENS_IDS, EOS, ID2TOK, KEY_IDS, MODE_IDS, N_DENSITY,
    N_REGISTER, N_VEL_BINS, PITCH_IDS, POS_IDS, REG_IDS, VEL_IDS,
    scale_pitch_classes,
)

# --- 緊張度カーブの形 -----------------------------------------------------
CURVE_SHAPES = {
    "flat":  lambda x: np.full_like(x, 0.5),
    "rise":  lambda x: x,                            # 徐々に盛り上がる
    "fall":  lambda x: 1.0 - x,                      # 徐々に鎮まる
    "arch":  lambda x: np.sin(np.pi * x),            # 山なり (中盤が最高潮)
    "valley": lambda x: 1.0 - np.sin(np.pi * x),
    "wave":  lambda x: 0.5 + 0.5 * np.sin(2 * np.pi * x - np.pi / 2),
    "build": lambda x: x ** 2,                       # 終盤で一気に
    "song":  lambda x: np.clip(                      # A-B-サビ-B 風
        0.25 + 0.75 * np.sin(np.pi * np.clip((x - 0.1) / 0.8, 0, 1)) ** 0.7,
        0, 1),
}


def make_curve(shape: str, n_bars: int) -> np.ndarray:
    """カーブ名または '0.2,0.5,1.0' 形式の指定から、小節ごとの緊張度を作る."""
    x = np.linspace(0.0, 1.0, max(2, n_bars))
    if shape in CURVE_SHAPES:
        return np.clip(CURVE_SHAPES[shape](x), 0.0, 1.0)
    # カンマ区切りの数値を線形補間する
    try:
        pts = [float(v) for v in shape.split(",")]
    except ValueError as e:
        raise ValueError(
            f"未知のカーブ '{shape}'. 使えるのは {list(CURVE_SHAPES)} "
            f"または '0.2,0.6,1.0' 形式") from e
    if len(pts) == 1:
        return np.full(max(2, n_bars), np.clip(pts[0], 0, 1))
    src = np.linspace(0.0, 1.0, len(pts))
    return np.clip(np.interp(x, src, pts), 0.0, 1.0)


def tension_to_density(t: float) -> int:
    """
    緊張度(0-1) -> 音の密度レベル.

    下限を1にしているのは、レベル0が「1小節に3音未満」= ほぼ無音であり、
    カーブの始点(緊張度0)がそのまま無音の小節を延々と生む事故を防ぐため。
    完全に静かな部分が欲しい場合は --density 0 で明示指定する。
    """
    return int(np.clip(round(1 + t * (N_DENSITY - 2)), 1, N_DENSITY - 1))


def tension_to_register(t: float) -> int:
    """
    緊張度(0-1) -> 音域レベル. 盛り上がるほど高い音域になる.

    レベル0(平均音高52未満)は学習データの0.2%しかなく、そこへ条件づけると
    モデルが学習していない領域に入って生成が崩れる。実際に十分な例がある
    1-3 の範囲に写像する。
    """
    return int(np.clip(round(1 + t * (N_REGISTER - 2)), 1, N_REGISTER - 1))


# 制御ブロックを構成するトークンの種類 (キュー照合に使う)
_TOKEN_GROUPS = [set(KEY_IDS), set(MODE_IDS), set(DENS_IDS), set(REG_IDS)]


def _same_group(a: int, b: int) -> bool:
    """2つのトークンが同じ種類 (KEY同士、DENS同士…) かどうか."""
    for g in _TOKEN_GROUPS:
        if a in g:
            return b in g
    return a == b


class MusicSteerer:
    """生成ロジットに音楽的な介入を加えるフック."""

    def __init__(self, key: int = 0, is_minor: bool = False,
                 scale_strength: float = 0.85,
                 tension: np.ndarray | None = None,
                 total_bars: int = 32,
                 density: int | None = None,
                 register: int | None = None,
                 vel_strength: float = 1.0,
                 density_strength: float = 1.0,
                 structure_strength: float = 0.0,
                 structure_period: int = 4,
                 device: str = "cpu"):
        self.key = int(key) % 12
        self.is_minor = bool(is_minor)
        self.scale_strength = float(scale_strength)
        self.total_bars = max(1, int(total_bars))
        self.tension = tension if tension is not None else make_curve("flat", total_bars)
        self.fixed_density = density
        self.fixed_register = register
        self.vel_strength = float(vel_strength)
        self.density_strength = float(density_strength)
        self.structure_strength = float(structure_strength)
        self.structure_period = max(1, int(structure_period))
        self.device = device

        # --- 調の内/外の音高クラス ---
        pcs = scale_pitch_classes(self.key, self.is_minor)
        self.in_scale = np.zeros(12, dtype=bool)
        for pc in pcs:
            self.in_scale[pc] = True

        # スケール外の PITCH トークンID
        self.out_pitch_ids = torch.tensor(
            [PITCH_IDS[p] for p in range(128) if not self.in_scale[p % 12]],
            dtype=torch.long, device=device)

        self.pitch_id_arr = torch.tensor(PITCH_IDS, dtype=torch.long, device=device)
        self.vel_id_arr = torch.tensor(VEL_IDS, dtype=torch.long, device=device)
        self.key_id_arr = torch.tensor(KEY_IDS, dtype=torch.long, device=device)
        self.mode_id_arr = torch.tensor(MODE_IDS, dtype=torch.long, device=device)
        self.dens_id_arr = torch.tensor(DENS_IDS, dtype=torch.long, device=device)
        self.reg_id_arr = torch.tensor(REG_IDS, dtype=torch.long, device=device)

        # --- 生成中の状態 ---
        self.bar = 0            # 今何小節目か
        self.pos = 0            # 小節内のどの位置か
        self._primed = False    # プロンプトを読み込み済みか
        self._queue: list[int] = []   # 次に強制的に出させるトークン列
        # 構造バイアス用: (小節, 拍位置) -> その位置で鳴った音高
        self.memory: dict[tuple[int, int], list[int]] = {}

    # ----------------------------------------------------------------
    def cur_tension(self) -> float:
        i = min(self.bar, self.total_bars - 1) / max(1, self.total_bars - 1)
        idx = int(round(i * (len(self.tension) - 1)))
        return float(self.tension[idx])

    def observe(self, tok_id: int):
        """
        生成されたトークンを1つ受け取って内部状態を更新する.

        GPT.generate はサンプリング直後にこれを呼ぶ。こうすることで
        毎ステップ idx をCPUに転送する (=GPU同期する) 必要がなくなり、
        生成が大幅に速くなる。
        """
        tok_id = int(tok_id)
        # キューの消費は「同じ種類のトークンが来たか」で判定する。
        # 完全一致にすると、プロンプト側の値とカーブが算出した値が
        # 1つでも食い違ったときにキューが減らず、制御トークンが
        # 二重に出力されてしまう。
        if self._queue and _same_group(tok_id, self._queue[0]):
            self._queue.pop(0)
        elif tok_id in KEY_IDS:
            # 制御ブロックが始まった。学習データでは必ず
            # KEY MODE DENS REG BAR の順に並ぶので、その通りに続けさせる。
            tension = self.cur_tension()
            dens = (self.fixed_density if self.fixed_density is not None
                    else tension_to_density(tension))
            reg = (self.fixed_register if self.fixed_register is not None
                   else tension_to_register(tension))
            self._queue = [MODE_IDS[1 if self.is_minor else 0],
                           DENS_IDS[int(np.clip(dens, 0, N_DENSITY - 1))],
                           REG_IDS[int(np.clip(reg, 0, N_REGISTER - 1))],
                           BAR_ID]

        t = ID2TOK.get(tok_id, "")
        if t == "BAR":
            self.bar += 1
            self.pos = 0
        elif t.startswith("POS_"):
            self.pos = int(t[4:])
        elif t.startswith("PITCH_"):
            self.memory.setdefault((self.bar, self.pos), []).append(int(t[6:]))

    # ----------------------------------------------------------------
    def __call__(self, logits: torch.Tensor, idx: torch.Tensor,
                 step: int) -> torch.Tensor:
        # 初回だけプロンプト全体を読み込む。以降は observe() が
        # 生成のたびに呼ばれるので、ここでGPUに触る必要はない。
        if not self._primed:
            for tok in idx[0].tolist():
                self.observe(tok)
            self._primed = True

        # 制御ブロックの途中なら、次に出るトークンは決まっている。
        # これを強制しないと "DENS_1 DENS_1 DENS_1 ..." のように
        # 同じ制御トークンを繰り返して曲が始まらないことがある。
        if self._queue:
            forced = torch.full_like(logits, -float("inf"))
            forced[:, self._queue[0]] = 0.0
            return forced

        logits = logits.clone()
        tension = self.cur_tension()

        # 指定した小節数に達するまでは曲を終わらせない
        if self.bar < self.total_bars:
            logits[:, EOS] = -float("inf")

        # 制御トークンは KEY から始まるブロックとしてのみ出す
        # (単独で MODE/DENS/REG が現れるのは学習データにない形)
        logits[:, self.mode_id_arr] = -float("inf")
        logits[:, self.dens_id_arr] = -float("inf")
        logits[:, self.reg_id_arr] = -float("inf")

        # --- A. 調性の制約 -------------------------------------------
        if self.scale_strength >= 0.999:
            # 1.0 を指定されたときは常に完全禁止 (緊張度でも緩めない)
            logits[:, self.out_pitch_ids] = -float("inf")
        elif self.scale_strength > 0 and len(self.out_pitch_ids):
            # 緊張が高いときは半音階を少し許して"濁り"を演出する
            strength = self.scale_strength * (1.0 - 0.45 * tension)
            logits[:, self.out_pitch_ids] -= 12.0 * strength

        # --- B. 緊張度カーブ -----------------------------------------
        # モデルは8小節ごとに制御ブロックを出すよう学習している。
        # その先頭のKEYだけ値を固定しておけば、続くMODE/DENS/REGは
        # observe() が積んだキューによってカーブどおりの値に書き換わる。
        self._force_choice(logits, self.key_id_arr, self.key)

        # 音の詰まり具合: 緊張が高いほど小節を早く閉じさせない。
        # 密度の制御トークンは8小節に1回しか出ないため、それだけでは
        # カーブへの追従が弱い。小節を閉じるBARトークンを直接操作して
        # 1小節あたりの音数をカーブに沿わせる。
        if self.density_strength > 0:
            logits[:, BAR_ID] -= self.density_strength * 3.0 * (tension - 0.5) * 2

        # 強さ(ベロシティ): 緊張が高いほど強く弾く。
        # 目標値との距離で罰を与えると1つの値に張り付いて演奏が平坦になるので、
        # 分布全体を上下にずらすだけにして、モデル本来のばらつきを残す。
        if self.vel_strength > 0:
            idx = torch.arange(N_VEL_BINS, device=logits.device,
                               dtype=logits.dtype)
            center = (N_VEL_BINS - 1) / 2.0
            logits[:, self.vel_id_arr] += (
                self.vel_strength * 1.2 * (tension - 0.5) * 2.0
                * (idx - center) / center)

        # --- C. 構造バイアス -----------------------------------------
        if self.structure_strength > 0:
            past = self.memory.get((self.bar - self.structure_period, self.pos))
            if past:
                ids = torch.tensor([PITCH_IDS[p] for p in past],
                                   dtype=torch.long, device=logits.device)
                logits[:, ids] += self.structure_strength * 2.5

        return logits

    @staticmethod
    def _force_choice(logits: torch.Tensor, group_ids: torch.Tensor,
                      keep: int):
        """あるトークン群のうち、指定した1つ以外を禁止する."""
        keep = int(keep)
        mask = torch.ones(len(group_ids), dtype=torch.bool,
                          device=group_ids.device)
        if 0 <= keep < len(group_ids):
            mask[keep] = False
        logits[:, group_ids[mask]] = -float("inf")


def describe_key(key: int, is_minor: bool) -> str:
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return f"{names[key % 12]}{'m' if is_minor else ' major'}"
