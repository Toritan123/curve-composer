"""
既存曲のパートだけを書き直す (インフィリング).

■ なぜ普通の言語モデルでこれができるのか

  GMトークナイザは1小節を「楽器ごとにまとめ、program番号の昇順」に並べる。

      BAR  INST_0 …ピアノ…  INST_33 …ベース…  INST_DRUM …ドラム…

  ベースを書き直したいなら、その小節の「BAR + ピアノ」までを文脈として
  与え、INST_33 に続く部分だけを生成させればよい。学習時とまったく同じ
  並びなので、特別な学習をしなくても素直に埋まる。

  ギターやドラム (自分より後ろのパート) は文脈に入らないが、これも学習時と
  同じ条件。左から右へ読むモデルのまま、パート単位の差し替えができる。

■ 生成中に守らせる文法

  POS -> PITCH -> DUR -> VEL の順、POS は小節内で単調増加 (学習データが
  そう並んでいる)。

  パートの終わりは「次の楽器トークン、または BAR」で判定する。
  楽器トークンを全部禁止して BAR だけを出口にすると、学習時に
  「ここでベースは終わり」を表していた INST_DRUM の確率が行き場を失い、
  そのぶんが「もう1音足す」に流れて音が詰まる (実測で1小節39音、
  本来の5倍)。禁止するのは順序を壊すもの (自分以下の番号) だけにする。
"""
from __future__ import annotations

import numpy as np
import torch

from src.tokenizer import STEPS_PER_BEAT, build_grid, scale_pitch_classes
from src.tokenizer_gm import (
    BAR_ID, BOS, DENS_IDS, DRUM_PROGRAM, DUR_IDS, EOS, ID2TOK, INST_IDS,
    KEY_IDS, MODE_IDS, PAD, PITCH_IDS, POS_IDS, REG_IDS, VEL_IDS,
)

CTRL_IDS = set(KEY_IDS) | set(MODE_IDS) | set(DENS_IDS) | set(REG_IDS)
_POS_SET, _PITCH_SET = set(POS_IDS), set(PITCH_IDS)
_DUR_SET, _VEL_SET, _INST_SET = set(DUR_IDS), set(VEL_IDS), set(INST_IDS)


def inst_token(prog: int) -> int:
    return INST_IDS[128 if prog >= DRUM_PROGRAM else prog]


def source_bpm(pm) -> float | None:
    """トークナイザが実際に使うテンポ (拍の倍/半分補正を含む) を返す."""
    grid = build_grid(pm)
    if grid is None or len(grid) < 2:
        return None
    step = float(np.median(np.diff(grid)))
    return 60.0 / (step * STEPS_PER_BEAT) if step > 0 else None


def parse_song(ids):
    """トークン列を (先頭, 小節のリスト) に分ける."""
    head, bars, ctrl = [], [], []
    cur, prog = None, None
    for t in ids:
        t = int(t)
        if t in (PAD, EOS):
            continue
        if t == BOS:
            head.append(t)
            continue
        if t in CTRL_IDS:
            ctrl.append(t)
            continue
        s = ID2TOK.get(t, "")
        if s == "BAR":
            cur = {"ctrl": ctrl, "tracks": {}}
            bars.append(cur)
            ctrl, prog = [], None
        elif t in _INST_SET:
            if cur is None:
                continue
            prog = DRUM_PROGRAM if s == "INST_DRUM" else int(s[5:])
            cur["tracks"].setdefault(prog, [])
        elif cur is not None and prog is not None:
            cur["tracks"][prog].append(t)
    return head, bars


def build_song(head, bars):
    """parse_song の逆. 楽器は program番号の昇順に並べ直す."""
    out = list(head)
    for b in bars:
        out += b["ctrl"]
        out.append(BAR_ID)
        for p in sorted(b["tracks"]):
            body = b["tracks"][p]
            if not body:
                continue
            out.append(inst_token(p))
            out += body
    out.append(EOS)
    return out


class _TrackFn:
    """1パートぶんを生成するあいだだけ効かせる制約."""

    def __init__(self, key: int, is_minor: bool, target: int,
                 scale_strength: float, device: str):
        self.is_drum = target >= DRUM_PROGRAM
        self.scale_strength = float(scale_strength)
        self.last_pos = -1
        self.expect = "POS"      # INST の直後は必ず POS
        self.n_notes = 0
        self.max_notes = 64

        pcs = scale_pitch_classes(int(key) % 12, bool(is_minor))
        self.out_pitch = torch.tensor(
            [PITCH_IDS[p] for p in range(128) if (p % 12) not in pcs],
            dtype=torch.long, device=device)
        self.pos_arr = torch.tensor(POS_IDS, dtype=torch.long, device=device)
        self.inst_arr = torch.tensor(INST_IDS, dtype=torch.long, device=device)
        self.ctrl_arr = torch.tensor(sorted(CTRL_IDS), dtype=torch.long,
                                     device=device)
        # 自分より後ろの楽器トークンは「パートの終わり」の合図として
        # そのまま出させる。禁止してよいのは順序を壊すものだけ。
        stop_from = (target + 1) if target < DRUM_PROGRAM else 129
        self.banned_inst = torch.tensor(INST_IDS[:stop_from],
                                        dtype=torch.long, device=device)
        self.stop_inst = torch.tensor(INST_IDS[stop_from:],
                                      dtype=torch.long, device=device)
        self.groups = {"POS": self.pos_arr,
                       "PITCH": torch.tensor(PITCH_IDS, dtype=torch.long,
                                             device=device),
                       "DUR": torch.tensor(DUR_IDS, dtype=torch.long,
                                           device=device),
                       "VEL": torch.tensor(VEL_IDS, dtype=torch.long,
                                           device=device)}

    def observe(self, tok_id: int):
        t = int(tok_id)
        if t in _POS_SET:
            self.last_pos = POS_IDS.index(t)
            self.expect = "PITCH"
        elif t in _PITCH_SET:
            self.n_notes += 1
            self.expect = "DUR"
        elif t in _DUR_SET:
            self.expect = "VEL"
        elif t in _VEL_SET:
            self.expect = "ANY"      # 次は POS か BAR (= パートの終わり)

    def __call__(self, logits, idx, step):
        logits = logits.clone()
        # 自分以下の楽器 (順序を壊す) と、制御トークンとEOSは出させない。
        # 自分より後ろの楽器はパートの終わりの合図なので、そのまま許す。
        logits[:, self.banned_inst] = -float("inf")
        logits[:, self.ctrl_arr] = -float("inf")
        logits[:, EOS] = -float("inf")

        if self.expect == "ANY":
            if self.n_notes >= self.max_notes:
                forced = torch.full_like(logits, -float("inf"))
                forced[:, BAR_ID] = 0.0
                return forced
            # VEL の次に来られるのは、位置を進める POS、同じ位置に重ねる
            # PITCH (和音)、そしてパートの終わり (BAR / 後ろの楽器) だけ。
            # DUR と VEL をここで許すと、音符の途中から始まる列ができる。
            mask = torch.full_like(logits, -float("inf"))
            mask[:, self.groups["POS"]] = 0.0
            mask[:, self.groups["PITCH"]] = 0.0
            mask[:, BAR_ID] = 0.0
            if len(self.stop_inst):
                mask[:, self.stop_inst] = 0.0
            logits = logits + mask
        else:
            # 音の途中では終わらせない (PITCH に DUR/VEL が付かない形を防ぐ)
            logits[:, BAR_ID] = -float("inf")
            logits[:, self.inst_arr] = -float("inf")
            keep = self.groups[self.expect]
            mask = torch.full_like(logits, -float("inf"))
            mask[:, keep] = 0.0
            logits = logits + mask

        # POS は小節内で単調増加 (学習データがそう並んでいる)
        if self.expect in ("POS", "ANY") and self.last_pos >= 0:
            logits[:, self.pos_arr[:self.last_pos + 1]] = -float("inf")

        # 調性の制約 (ドラムは音高が打楽器の種類なので対象外)
        if self.expect == "PITCH" and not self.is_drum \
                and self.scale_strength > 0 and len(self.out_pitch):
            if self.scale_strength >= 0.999:
                logits[:, self.out_pitch] = -float("inf")
            else:
                logits[:, self.out_pitch] -= 12.0 * self.scale_strength
        return logits


def replace_track(model, ids, target: int, *, key: int = 0,
                  is_minor: bool = False, device: str = "cpu",
                  temperature: float = 1.0, top_k: int | None = None,
                  top_p: float | None = None, scale_strength: float = 0.8,
                  every_bar: bool | None = None, progress=None):
    """
    ids のうち target パートだけを書き直した新しいトークン列を返す.

    every_bar=None のとき、元曲でそのパートが鳴っていた小節だけに置く。
    編曲上の出入り (Bメロでドラムが抜ける等) をそのまま残すため。
    元曲に無いパートを足す場合は全小節に置く。
    """
    head, bars = parse_song(ids)
    if not bars:
        return None
    existed = any(target in b["tracks"] for b in bars)
    if every_bar is None:
        every_bar = not existed

    out = list(head)
    for bi, b in enumerate(bars):
        out += b["ctrl"]
        out.append(BAR_ID)
        others = {p: v for p, v in b["tracks"].items() if p != target and v}
        for p in sorted(p for p in others if p < target):
            out.append(inst_token(p))
            out += others[p]

        if every_bar or target in b["tracks"]:
            fn = _TrackFn(key, is_minor, target, scale_strength, device)
            prefix = out + [inst_token(target)]
            idx = torch.tensor([prefix], dtype=torch.long, device=device)
            body = []

            # observe は generate 側が呼ぶ (logit_fn.observe を見ている)。
            # ここで呼ぶと二重に数えることになる。
            def stop(tok, step, _b=body):
                t = int(tok)
                if t == BAR_ID or t in _INST_SET:
                    return True          # パートの終わり
                _b.append(t)
                return False

            gen = model.generate(idx, max_new_tokens=fn.max_notes * 4 + 8,
                                 temperature=temperature, top_k=top_k,
                                 top_p=top_p, eos_id=None,
                                 logit_fn=fn, callback=stop)
            del gen
            # 途中で切れた音 (PITCH に DUR/VEL が付いていない) は捨てる
            while body and body[-1] not in _VEL_SET:
                body.pop()
            if body:
                out.append(inst_token(target))
                out += body

        for p in sorted(p for p in others if p > target):
            out.append(inst_token(p))
            out += others[p]
        if progress:
            progress(bi + 1, len(bars))

    out.append(EOS)
    return out


def drop_track(ids, prog: int):
    """指定パートを取り除いたトークン列を返す (音色の差し替え用)."""
    head, bars = parse_song(ids)
    for b in bars:
        b["tracks"].pop(prog, None)
    return build_song(head, bars)
