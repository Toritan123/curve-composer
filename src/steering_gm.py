"""
GMマルチトラック用の生成時ステアリング.

単一楽器版 (src/steering.py) との違いは「パートごとに別々に効かせる」点。
これがこのプロジェクトの中心的な差別化要素になっている。

  1. 編成の固定 (palette)
     使ってよい楽器を宣言すると、それ以外の楽器トークンを禁止する。
     「ピアノ・ベース・ドラムだけで書け」が確実に守られる。

  2. パート別の緊張度カーブ (per-track curves)
     楽器ごとに別のカーブを与えられる。
     例: ドラムは終始一定、ベースはサビだけ密に、弦は後半で盛り上がる。
     既存モデルは曲全体に1つの条件を与えるだけのものが多く、
     生成の途中でパートごとに効かせる仕組みはあまり無い。

  3. 調性の制約
     スケール外の音を抑える。ドラムは音高が打楽器の種類を表すので対象外。

いずれも学習をやり直さずに、確率を書き換えるだけで実現している。
"""
from __future__ import annotations

import numpy as np
import torch

from src.steering import make_curve, tension_to_density, tension_to_register
from src.tokenizer_gm import (
    BAR_ID, DENS_IDS, DRUM_PROGRAM, EOS, GM_FAMILIES, ID2TOK, INST_IDS,
    KEY_IDS, MODE_IDS, N_DENSITY, N_REGISTER, N_VEL_BINS, PITCH_IDS, REG_IDS,
    VEL_IDS, program_name,
)
from src.tokenizer import scale_pitch_classes

# よく使う編成のプリセット (program番号, 128=ドラム)
ENSEMBLES = {
    "piano":       [0],
    "pianotrio":   [0, 32, 128],                 # ピアノ+ベース+ドラム
    "band":        [0, 30, 33, 128],             # ピアノ+歪みギター+ベース+ドラム
    "rock":        [29, 30, 33, 128],            # ギター2+ベース+ドラム
    "strings":     [40, 41, 42, 43],             # 弦楽四重奏
    "orchestra":   [48, 60, 71, 42, 33],         # 弦+ホルン+クラリネット+チェロ+バス
    "synth":       [80, 81, 88, 38, 128],        # リード+パッド+シンセベース+ドラム
    "jazz":        [0, 32, 128, 65],             # ピアノ+ウッドベース+ドラム+サックス
}


def parse_instruments(spec: str) -> list[int]:
    """
    "0,32,drums" や "piano,bass,drums" や "band" を program番号のリストにする.
    """
    spec = spec.strip().lower()
    if spec in ENSEMBLES:
        return list(ENSEMBLES[spec])
    out = []
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if p in ("drum", "drums", "128"):
            out.append(DRUM_PROGRAM)
        elif p.isdigit():
            v = int(p)
            if not 0 <= v <= 128:
                raise SystemExit(f"[!] program番号は0-128です: {p}")
            out.append(v)
        elif p in GM_FAMILIES:
            out.append(list(GM_FAMILIES[p])[0])   # ファミリーの代表音色
        else:
            raise SystemExit(
                f"[!] 楽器 '{p}' が不明です。0-127の番号, drums, "
                f"{list(GM_FAMILIES)}, または編成名 {list(ENSEMBLES)}")
    return out


def _inst_token(prog: int) -> int:
    return INST_IDS[128 if prog >= DRUM_PROGRAM else prog]


class GMSteerer:
    """GMマルチトラック生成用のロジット介入フック."""

    def __init__(self, key: int = 0, is_minor: bool = False,
                 instruments: list[int] | None = None,
                 total_bars: int = 32,
                 curve=None,
                 track_curves: dict[int, np.ndarray] | None = None,
                 scale_strength: float = 0.8,
                 dynamics: float = 1.0,
                 structure_strength: float = 0.6,
                 structure_period: int = 4,
                 ensemble_push: float = 1.5,
                 device: str = "cpu"):
        self.key = int(key) % 12
        self.is_minor = bool(is_minor)
        self.total_bars = max(1, int(total_bars))
        self.curve = curve if curve is not None else make_curve("flat", total_bars)
        self.track_curves = track_curves or {}
        self.scale_strength = float(scale_strength)
        self.dynamics = float(dynamics)
        self.structure_strength = float(structure_strength)
        self.structure_period = max(1, int(structure_period))
        self.ensemble_push = float(ensemble_push)
        self.used: set[int] = set()
        self.notes_in_bar = 0
        self.max_notes_per_bar = 200
        self.after_note = False      # 直前が VEL (音が完結した直後) か

        self.palette = list(instruments) if instruments else None
        if self.palette:
            allowed = {_inst_token(p) for p in self.palette}
            self.banned_inst = torch.tensor(
                [t for t in INST_IDS if t not in allowed],
                dtype=torch.long, device=device)
        else:
            self.banned_inst = torch.tensor([], dtype=torch.long, device=device)

        pcs = scale_pitch_classes(self.key, self.is_minor)
        self.out_pitch_ids = torch.tensor(
            [PITCH_IDS[p] for p in range(128) if (p % 12) not in pcs],
            dtype=torch.long, device=device)
        self.vel_id_arr = torch.tensor(VEL_IDS, dtype=torch.long, device=device)
        self.key_id_arr = torch.tensor(KEY_IDS, dtype=torch.long, device=device)
        self.mode_id_arr = torch.tensor(MODE_IDS, dtype=torch.long, device=device)
        self.dens_id_arr = torch.tensor(DENS_IDS, dtype=torch.long, device=device)
        self.reg_id_arr = torch.tensor(REG_IDS, dtype=torch.long, device=device)

        # 生成中の状態
        self.bar = 0
        self.pos = 0
        self.cur_prog: int | None = None
        self._primed = False
        self._queue: list[int] = []
        self.memory: dict[tuple, list[int]] = {}

    # ------------------------------------------------------------------
    def tension(self, prog: int | None = None) -> float:
        """今の小節の緊張度. パート別カーブがあればそれを使う."""
        c = self.track_curves.get(prog, self.curve) if prog is not None else self.curve
        i = min(self.bar, self.total_bars - 1) / max(1, self.total_bars - 1)
        return float(c[int(round(i * (len(c) - 1)))])

    def observe(self, tok_id: int):
        tok_id = int(tok_id)
        if self._queue and _same_kind(tok_id, self._queue[0]):
            self._queue.pop(0)
        elif tok_id in KEY_IDS:
            t = self.tension()
            self._queue = [MODE_IDS[1 if self.is_minor else 0],
                           DENS_IDS[tension_to_density(t)],
                           REG_IDS[tension_to_register(t)],
                           BAR_ID]

        s = ID2TOK.get(tok_id, "")
        self.after_note = s.startswith("VEL_")
        if s == "BAR":
            self.bar += 1; self.pos = 0; self.cur_prog = None
            self.notes_in_bar = 0
        elif s == "INST_DRUM":
            self.cur_prog = DRUM_PROGRAM; self.pos = 0
            self.used.add(DRUM_PROGRAM)
        elif s.startswith("INST_"):
            self.cur_prog = int(s[5:]); self.pos = 0
            self.used.add(self.cur_prog)
        elif s.startswith("POS_"):
            self.pos = int(s[4:])
        elif s.startswith("PITCH_"):
            self.notes_in_bar += 1
            self.memory.setdefault((self.cur_prog, self.bar, self.pos),
                                   []).append(int(s[6:]))

    # ------------------------------------------------------------------
    def __call__(self, logits, idx, step):
        if not self._primed:
            for t in idx[0].tolist():
                self.observe(t)
            self._primed = True

        if self._queue:
            forced = torch.full_like(logits, -float("inf"))
            forced[:, self._queue[0]] = 0.0
            return forced

        logits = logits.clone()
        prog = self.cur_prog
        is_drum = prog is not None and prog >= DRUM_PROGRAM
        t = self.tension(prog)

        # 指定の小節数までは終わらせない
        if self.bar < self.total_bars:
            logits[:, EOS] = -float("inf")

        # 1. 編成の固定 + 宣言したのに未登場のパートを後押しする
        if len(self.banned_inst):
            logits[:, self.banned_inst] = -float("inf")
        if self.palette and self.ensemble_push > 0:
            unused = [p for p in self.palette if p not in self.used]
            if unused:
                ids = torch.tensor([_inst_token(p) for p in unused],
                                   dtype=torch.long, device=logits.device)
                logits[:, ids] += self.ensemble_push

        # 制御トークンは KEY から始まるブロックとしてのみ許す
        logits[:, self.mode_id_arr] = -float("inf")
        logits[:, self.dens_id_arr] = -float("inf")
        logits[:, self.reg_id_arr] = -float("inf")
        _keep_only(logits, self.key_id_arr, self.key)

        # 2. 調性の制約 (ドラムは音高=打楽器の種類なので対象外)
        if not is_drum and self.scale_strength > 0 and len(self.out_pitch_ids):
            if self.scale_strength >= 0.999:
                logits[:, self.out_pitch_ids] = -float("inf")
            else:
                logits[:, self.out_pitch_ids] -= \
                    12.0 * self.scale_strength * (1.0 - 0.45 * t)

        # 3. パート別の強弱と密度
        if self.dynamics > 0:
            # 分布を上下にずらすだけにして、演奏のばらつきを保つ
            vidx = torch.arange(N_VEL_BINS, device=logits.device,
                                dtype=logits.dtype)
            center = (N_VEL_BINS - 1) / 2.0
            logits[:, self.vel_id_arr] += (
                self.dynamics * 1.2 * (t - 0.5) * 2.0 * (vidx - center) / center)
            # 緊張が高いほど小節を早く閉じさせない = 音が詰まる
            # 係数を強くしすぎると1小節に音を詰め込みすぎる。
            # 学習データは1小節33音程度で、3.0では倍以上になった。
            logits[:, BAR_ID] -= self.dynamics * 1.5 * (t - 0.5) * 2

        # 安全弁: 1小節に詰め込みすぎたら小節を閉じさせる。
        # 密度の抑制とEOS禁止が重なると、モデルが小節を閉じられないまま
        # 音を出し続けることがある (実測で1小節945音)。
        # 押し上げるだけでは足りないことがあるため、限界の2倍を超えたら
        # 「音が完結した直後」に限ってBARを強制する。
        # 音の途中で切ると PITCH に DUR/VEL が付かない形になるので、
        # 直前が VEL のときだけ実行する。
        if self.notes_in_bar > self.max_notes_per_bar:
            if self.notes_in_bar > self.max_notes_per_bar * 2 and self.after_note:
                forced = torch.full_like(logits, -float("inf"))
                forced[:, BAR_ID] = 0.0
                return forced
            logits[:, BAR_ID] += 6.0

        # 4. 構造 (同じパートの N小節前・同じ拍 を参照)
        if self.structure_strength > 0 and prog is not None:
            past = self.memory.get((prog, self.bar - self.structure_period,
                                    self.pos))
            if past:
                ids = torch.tensor([PITCH_IDS[p] for p in past],
                                   dtype=torch.long, device=logits.device)
                logits[:, ids] += self.structure_strength * 2.5

        return logits


_KINDS = [set(KEY_IDS), set(MODE_IDS), set(DENS_IDS), set(REG_IDS)]


def _same_kind(a: int, b: int) -> bool:
    for g in _KINDS:
        if a in g:
            return b in g
    return a == b


def _keep_only(logits, group, keep):
    mask = torch.ones(len(group), dtype=torch.bool, device=group.device)
    if 0 <= int(keep) < len(group):
        mask[int(keep)] = False
    logits[:, group[mask]] = -float("inf")
