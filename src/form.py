"""
曲の構成 (Aメロ・Bメロ・サビ) に沿って1曲を組み立てる.

モデルが一度に見えるのは約10小節なので、30小節前のサビを思い出すことは
できない。実際の曲では、17小節目以降の8小節のまとまりの約4割が、離れた
場所にある8小節をほぼそのまま繰り返している (Lakhの検証曲100曲で0.41)。
そこで構成をこちらが持ち、

  - 初めて出る区間はモデルが書く (直前の数小節を手がかりにする)
  - 二度目からは前の内容を呼び戻し、つなぎ目の1小節だけ書き直す
  - 区間ごとに音量・密度・音域・使う楽器を変え、サビを目立たせる
  - サビがAメロや直前の区間より薄くなったら、加減を変えて書き直す

すべて生成時の処理で、学習し直しは要らない。
"""
import re

import numpy as np
import torch

from .infill import build_song, parse_song
from .steering import tension_to_register
from .steering_gm import GMSteerer
from .tokenizer_gm import (
    BAR_ID, BAR_STEPS, BOS, DENS_IDS, DRUM_PROGRAM, DUR_IDS, EOS, KEY_IDS, MODE_IDS,
    PITCH_IDS, POS_IDS, REG_IDS, VEL_IDS,
)

# 文字 = 区間の種類, 数字 = 小節数. 同じ文字は同じ内容が戻ってくる
FORMS = {
    "pop": "I4 A8 B8 C8 A8 B8 C8 D8 C8 O4",
    "short": "I4 A8 C8 A8 C8 O4",
    "aaba": "A8 A8 B8 A8",
}
NAMES = {"I": "イントロ", "A": "Aメロ", "B": "Bメロ", "C": "サビ",
         "D": "Cメロ", "O": "アウトロ"}
# 0.5 より低いと小節を早く閉じる方向に働き、音がかなり減る
ENERGY = {"I": 0.45, "A": 0.55, "B": 0.70, "C": 1.00, "D": 0.60, "O": 0.40}
# 密度の印 (DENS) は、実曲の79%が最大の3で、2は「静かな場所」を意味する。
# 本編は3にして、区間の差は強さ・楽器・音域でつける
DENSITY = {"I": 2, "O": 2}
# サビの音数はAメロの何倍がよいか。実曲では、一番厚い8小節が静かめの8小節の
# 1.22〜1.62倍 (195曲の中央50%、中央値1.38)
LIFT = (1.25, 1.7)
LIFT_PREV = (1.05, 1.4)      # 直前の区間 (Bメロ) と比べた倍率
CRASH = 49
_VEL_POS = {t: i for i, t in enumerate(VEL_IDS)}
_PITCH_POS = {t: i for i, t in enumerate(PITCH_IDS)}
_POS_SET = set(POS_IDS)


def parse_form(spec: str) -> list[tuple[str, int]]:
    """'pop' や 'A8 B8 C8' を [(文字, 小節数), ...] にする."""
    out = []
    for w in FORMS.get(spec.strip().lower(), spec).replace(",", " ").split():
        m = re.fullmatch(r"([A-Za-z])(\d*)", w)
        n = int(m.group(2) or 8) if m else 0
        if not m or not 1 <= n <= 32:
            raise ValueError(f"構成 '{w}' が読めません. {list(FORMS)} または "
                             "'I4 A8 B8 C8' の形 (小節数は1〜32) で指定します")
        out.append((m.group(1).upper(), n))
    if not out:
        raise ValueError("構成が空です")
    return out


def section_palette(palette: list[int], label: str) -> list[int]:
    """静かな区間では伴奏を1つ休ませ、サビで全員そろうようにする."""
    if label not in "IAO" or len(palette) < 4:
        return list(palette)
    chords = [p for p in palette if p < DRUM_PROGRAM and not 32 <= p < 40]
    if len(chords) < 2:
        return list(palette)
    return [p for p in palette if p != max(chords)]


def louder(bar: dict, step: int = 1) -> dict:
    """小節全体の強さを step 段だけ上げる."""
    top = len(VEL_IDS) - 1
    return {"ctrl": list(bar["ctrl"]), "tracks": {
        p: [VEL_IDS[min(top, _VEL_POS[t] + step)] if t in _VEL_POS else t
            for t in body]
        for p, body in bar["tracks"].items()}}


def note_rate(bars: list[dict]) -> float:
    """1小節あたりの音数."""
    return sum(t in _PITCH_POS for b in bars for body in b["tracks"].values()
               for t in body) / max(1, len(bars))


def lead_pitch(bars: list[dict]) -> float | None:
    """ベースとドラムを除いた音の平均の高さ."""
    p = [_PITCH_POS[t] for b in bars for prog, body in b["tracks"].items()
         if prog < DRUM_PROGRAM and not 32 <= prog < 40
         for t in body if t in _PITCH_POS]
    return float(np.mean(p)) if p else None


def lift_gap(chorus: list[dict], verse: list[dict],
             prev: list[dict] | None = None) -> tuple[float, int]:
    """
    サビの盛り上がりを (目標からのずれ, 向き) で返す. ずれ0なら合格.
    向きは -1 なら薄すぎ、1 なら厚すぎ、0 なら音数は範囲内.
    """
    n = max(0.05, note_rate(chorus))
    va = max(1.0, note_rate(verse))
    vb = note_rate(prev) if prev else 0.0
    lo, hi = (max(x * va, y * vb) for x, y in zip(LIFT, LIFT_PREV))
    side = -1 if n < lo else 1 if n > hi else 0
    gap = float(abs(np.log(n / min(max(n, lo), hi))))
    a, b = lead_pitch(verse), lead_pitch(chorus)
    if b is None:
        gap += 1.0                                  # ベースとドラムだけ
    elif a is not None:
        gap += max(0.0, a - 2 - b) * 0.05           # Aメロより低く沈んでいる
    return gap, side


def add_crash(bar: dict) -> dict:
    """小節の頭にクラッシュシンバルを足す (頭にドラムが鳴るときだけ)."""
    out = _copy(bar)
    body = out["tracks"].get(DRUM_PROGRAM, [])
    if len(body) < 2 or body[0] != POS_IDS[0]:
        return out
    end = next((i for i, t in enumerate(body) if i and t in _POS_SET), len(body))
    if PITCH_IDS[CRASH] not in body[:end]:
        k = 2                                       # 最初の音の長さと強さの後ろ
        while k < end and body[k] not in _PITCH_POS:
            k += 1
        body.insert(k, PITCH_IDS[CRASH])            # 強さは直前の音を引き継ぐ
    return out


def closing_bar(bar: dict, key: int, is_minor: bool) -> dict:
    """最後の小節を、主和音を1小節伸ばすだけの形にして曲を締める."""
    triad = {(key + k) % 12 for k in (0, 3 if is_minor else 4, 7)}
    out = {}
    for prog, body in bar["tracks"].items():
        pitches = [_PITCH_POS[t] for t in body if t in _PITCH_POS]
        if not pitches:
            continue
        if prog >= DRUM_PROGRAM:
            notes = [36, 49]                        # キックとクラッシュ
        else:
            allowed = {key % 12} if 32 <= prog < 40 else triad
            near = [min((q for q in range(128) if q % 12 in allowed),
                        key=lambda q, p=p: (abs(q - p), q)) for p in pitches]
            notes = sorted(set(near))[:1 if 32 <= prog < 40 else 4]
        out[prog] = [POS_IDS[0]]
        for k, q in enumerate(notes):
            out[prog] += [PITCH_IDS[q]] + (
                [DUR_IDS[BAR_STEPS - 1], VEL_IDS[len(VEL_IDS) // 2]] if k == 0 else [])
    return {"ctrl": list(bar["ctrl"]), "tracks": out}


def _copy(bar):
    return {"ctrl": list(bar["ctrl"]),
            "tracks": {p: list(v) for p, v in bar["tracks"].items()}}


class SongBuilder:
    def __init__(self, model, palette, key=0, is_minor=False, device="cpu",
                 context_bars=4, sampling=None, steer=None, tries=4):
        self.model, self.palette = model, list(palette)
        self.key, self.is_minor, self.device = int(key) % 12, bool(is_minor), device
        self.context_bars = context_bars
        self.sampling = sampling or {}
        self.steer = steer or {}
        self.tries = max(1, int(tries))             # サビを書き直す回数の上限

    def _ctrl(self, energy, density):
        return [KEY_IDS[self.key], MODE_IDS[int(self.is_minor)],
                DENS_IDS[density],
                REG_IDS[tension_to_register(energy)]]

    def write(self, n: int, energy: float, palette, fresh: bool,
              before: list[dict], density: int = 3, push: float = 1.0) -> list[dict]:
        """
        before の続きに n 小節を書く. fresh=True なら旋律を引きずらない.
        push は強弱と密度の効きの倍率 (大きいほどサビが厚くなる).
        """
        tail = before[-self.context_bars:]
        prompt = [t for t in build_song([] if tail else [BOS], tail) if t != EOS]
        prompt += self._ctrl(energy, density)
        total = len(tail) + n
        # 区間の中では、終わりに向けて少しだけ盛り上げる
        ramp = np.clip(np.linspace(energy - 0.05, energy + 0.05, max(2, n)), 0, 1)
        curve = np.r_[np.full(len(tail), energy), ramp]
        st = GMSteerer(key=self.key, is_minor=self.is_minor,
                       instruments=palette, total_bars=total + 1, curve=curve,
                       device=self.device,
                       **{**self.steer,
                          "dynamics": self.steer.get("dynamics", 1.0) * push})
        # 手がかりに今回休む楽器が入っていてもよいように、先に読ませておく
        for t in prompt:
            st.observe(t)
        st._primed = True
        st.seen_in_section = set()
        if fresh:
            st.memory.clear()
        seen = {"bars": 0}

        def stop(tok, step):
            seen["bars"] += tok == BAR_ID
            return seen["bars"] > n

        idx = torch.tensor([prompt], dtype=torch.long, device=self.device)
        out = self.model.generate(idx, max_new_tokens=n * 320 + 200, eos_id=EOS,
                                  logit_fn=st, callback=stop, **self.sampling)
        ids = self._ctrl(energy, density) + out[0, len(prompt):].tolist()
        got = parse_song(ids)[1][:n]
        while len(got) < n:                  # 上限に達して足りないとき
            got.append({"ctrl": [], "tracks": {}})
        return got

    def write_chorus(self, n: int, energy: float, palette, before: list[dict],
                     verse: list[dict], density: int = 3,
                     prev: list[dict] | None = None) -> list[dict]:
        """Aメロと直前の区間より盛り上がるサビを書く. 足りなければ加減を変えて書き直す."""
        push, best, best_gap = 1.0, None, None
        for _ in range(self.tries):
            got = self.write(n, energy, palette, True, before, density, push)
            gap, side = lift_gap(got, verse, prev)
            if best is None or gap < best_gap:
                best, best_gap = got, gap
            if gap == 0:
                break
            if side < 0:
                push = min(2.5, push + 0.5)
            elif side > 0:
                push = max(0.0, push - 0.5)
        return best

    def build(self, form, rewrite_last: bool = True):
        """構成どおりに曲を作る. (トークン列, 区間の一覧) を返す."""
        first: dict[str, list[dict]] = {}
        parts: list[list[dict]] = [[] for _ in form]
        # イントロを最初に書くと、その静けさを手がかりに曲全体が薄くなる。
        # 本編を先に書き、イントロは本編の頭を、アウトロはイントロ (無ければ
        # 本編の頭) を手がかりにして後から書く。
        body = [i for i, (s, _) in enumerate(form) if s not in "IO"]
        edges = [i for i in range(len(form)) if i not in body]
        chorus = [i for i in body if form[i][0] == "C"]
        song: list[dict] = []
        for i in body + edges:
            label, n = form[i]
            energy = ENERGY.get(label, 0.5)
            pal = section_palette(self.palette, label)
            if label in "IO":
                src = first.get("I") or (parts[body[0]] if body else [])
                before = src[:self.context_bars]
            else:
                before = song
            known = first.get(label)
            if known is None:
                if label == "C" and "A" in first:
                    new = self.write_chorus(n, energy, pal, before, first["A"],
                                            DENSITY.get(label, 3), parts[i - 1]
                                            if i - 1 in body else None)
                else:
                    new = self.write(n, energy, pal, True, before,
                                     DENSITY.get(label, 3))
                if label == "C":
                    new[0] = add_crash(new[0])
                first[label] = [_copy(b) for b in new]
            else:
                keep = min(n, len(known))
                # 次の区間へのつなぎは、行き先に合わせて書き直す
                if rewrite_last and keep == n and n >= 4:
                    keep -= 1
                new = [_copy(b) for b in known[:keep]]
                if keep < n:
                    new += self.write(n - keep, energy, pal, False,
                                      before + new, DENSITY.get(label, 3))
                if len(chorus) > 1 and i == chorus[-1]:
                    new = [louder(b) for b in new]
            parts[i] = new
            if label not in "IO":
                song = song + new
        if form[-1][0] == "O" and form[-1][1] >= 2:
            parts[-1][-1] = closing_bar(parts[-1][-1], self.key, self.is_minor)
        plan, seen, start = [], set(), 0
        for label, n in form:
            plan.append({"label": label, "start": start, "bars": n,
                         "returned": label in seen})
            seen.add(label)
            start += n
        return build_song([BOS], [b for p in parts for b in p]), plan
