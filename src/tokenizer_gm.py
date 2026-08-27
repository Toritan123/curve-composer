"""
GM マルチトラック用のトークナイザ.

src/tokenizer.py が「全パートを1本に潰したピアノ譜」を扱うのに対し、
こちらは General MIDI の編成をそのまま扱う:

  - 128種のGM音色 + ドラムを楽器トークンで区別する
  - 小節ごとに「どの楽器が何を弾くか」をまとめて並べる
  - ドラムは音高がそのまま打楽器の種類 (GMドラムマップ) を表す

■ 並べ方 (小節ごと・楽器ごとにまとめる)

    BAR
      INST_0   POS_0 PITCH_60 DUR_4 VEL_5  POS_4 PITCH_64 DUR_4 VEL_5
      INST_33  POS_0 PITCH_36 DUR_8 VEL_6
      INST_DRUM POS_0 PITCH_36 DUR_1 VEL_7  POS_4 PITCH_38 DUR_1 VEL_6
    BAR
      ...

  楽器トークンを音符ごとではなく「小節×楽器」ごとに1つだけ置くことで、
  系列長を抑えつつ、どの音がどのパートのものかを常に明確にしている。
  この形はパート単位の差し替え(インフィリング)とも相性がよい。

■ なぜ楽器を絞るのか
  実際のGM MIDIは9チャンネル前後を使い、1小節が数百トークンになる。
  文脈長が足りなくなるので、音数の多い主要パートだけを残す
  (max_tracks)。ドラムは音楽の骨格なので優先的に残す。
"""
from __future__ import annotations

import collections

import numpy as np
import pretty_midi

from src.tokenizer import (
    BAR_STEPS, MAX_DUR, MAX_EMPTY_BARS, N_DENSITY, N_REGISTER, N_VEL_BINS,
    STEPS_PER_BEAT, build_grid, best_bar_phase, estimate_key,
    _density_level, _register_level, _vel_bin,
)

CHUNK_BARS = 8          # 制御トークンを入れる間隔
MAX_TRACKS = 6          # 1曲で残す最大パート数
DRUM_PROGRAM = 128      # ドラムを表す仮想的なprogram番号

PAD, BOS, EOS = 0, 1, 2
_SPECIAL = ["PAD", "BOS", "EOS"]


def build_vocab():
    toks = list(_SPECIAL)
    toks += ["BAR"]
    toks += [f"POS_{i}" for i in range(BAR_STEPS)]
    toks += [f"INST_{p}" for p in range(128)] + ["INST_DRUM"]
    toks += [f"PITCH_{p}" for p in range(128)]
    toks += [f"DUR_{d}" for d in range(1, MAX_DUR + 1)]
    toks += [f"VEL_{v}" for v in range(N_VEL_BINS)]
    toks += [f"KEY_{k}" for k in range(12)]
    toks += ["MODE_maj", "MODE_min"]
    toks += [f"DENS_{d}" for d in range(N_DENSITY)]
    toks += [f"REG_{r}" for r in range(N_REGISTER)]
    tok2id = {t: i for i, t in enumerate(toks)}
    return tok2id, {i: t for t, i in tok2id.items()}


TOK2ID, ID2TOK = build_vocab()
VOCAB_SIZE = len(TOK2ID)

BAR_ID = TOK2ID["BAR"]
POS_IDS = [TOK2ID[f"POS_{i}"] for i in range(BAR_STEPS)]
INST_IDS = [TOK2ID[f"INST_{p}"] for p in range(128)] + [TOK2ID["INST_DRUM"]]
PITCH_IDS = [TOK2ID[f"PITCH_{p}"] for p in range(128)]
DUR_IDS = [TOK2ID[f"DUR_{d}"] for d in range(1, MAX_DUR + 1)]
VEL_IDS = [TOK2ID[f"VEL_{v}"] for v in range(N_VEL_BINS)]
KEY_IDS = [TOK2ID[f"KEY_{k}"] for k in range(12)]
MODE_IDS = [TOK2ID["MODE_maj"], TOK2ID["MODE_min"]]
DENS_IDS = [TOK2ID[f"DENS_{d}"] for d in range(N_DENSITY)]
REG_IDS = [TOK2ID[f"REG_{r}"] for r in range(N_REGISTER)]

PITCH_ID_MIN, PITCH_ID_MAX = PITCH_IDS[0], PITCH_IDS[-1]
INST_ID_MIN, INST_ID_MAX = INST_IDS[0], INST_IDS[-1]

# GM音色ファミリー (楽器指定を人が書きやすくするため)
GM_FAMILIES = {
    "piano": range(0, 8), "chromatic": range(8, 16), "organ": range(16, 24),
    "guitar": range(24, 32), "bass": range(32, 40), "strings": range(40, 48),
    "ensemble": range(48, 56), "brass": range(56, 64), "reed": range(64, 72),
    "pipe": range(72, 80), "lead": range(80, 88), "pad": range(88, 96),
    "fx": range(96, 104), "ethnic": range(104, 112), "percussive": range(112, 120),
    "sfx": range(120, 128),
}


def program_name(p: int) -> str:
    if p >= DRUM_PROGRAM:
        return "Drums"
    for name, rng in GM_FAMILIES.items():
        if p in rng:
            return f"{name}:{p}"
    return str(p)


def _select_tracks(pm, max_tracks: int):
    """
    音数の多い順に主要パートを選ぶ. ドラムは1つだけ優先的に残す.
    戻り値: [(program, [pretty_midi.Note, ...]), ...]
    """
    groups: dict[int, list] = collections.defaultdict(list)
    for inst in pm.instruments:
        key = DRUM_PROGRAM if inst.is_drum else int(inst.program)
        groups[key].extend(inst.notes)

    drums = groups.pop(DRUM_PROGRAM, None)
    ranked = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    chosen = []
    if drums and len(drums) >= 8:
        chosen.append((DRUM_PROGRAM, drums))
    for prog, notes in ranked:
        if len(chosen) >= max_tracks:
            break
        if len(notes) >= 8:
            chosen.append((prog, notes))
    return chosen


def encode_midi(path: str, max_tracks: int = MAX_TRACKS,
                with_control: bool = True) -> list[int]:
    """GM MIDI を1本のトークン列にする. 失敗時は空リスト."""
    try:
        pm = pretty_midi.PrettyMIDI(path)
    except Exception:
        return []

    grid = build_grid(pm)
    if grid is None:
        return []

    tracks = _select_tracks(pm, max_tracks)
    if not tracks:
        return []

    # すべての音の時刻をまとめてグリッド番号に変換する
    all_notes = [(n, prog) for prog, notes in tracks for n in notes]
    if len(all_notes) < 32:
        return []
    starts = np.array([n.start for n, _ in all_notes])
    ends = np.array([n.end for n, _ in all_notes])

    def nearest(times):
        idx = np.clip(np.searchsorted(grid, times), 0, len(grid) - 1)
        left = np.clip(idx - 1, 0, len(grid) - 1)
        return np.where(np.abs(grid[left] - times) < np.abs(grid[idx] - times),
                        left, idx)

    si, ei = nearest(starts), nearest(ends)
    phase = best_bar_phase(si, len(grid))

    # (小節 -> 楽器 -> [(位置, 音高, 長さ, 強さ)])
    bars: dict[int, dict[int, list]] = collections.defaultdict(
        lambda: collections.defaultdict(list))
    for k, (n, prog) in enumerate(all_notes):
        s = int(si[k]) - phase + BAR_STEPS
        d = int(max(1, min(int(ei[k]) - int(si[k]), MAX_DUR)))
        bars[s // BAR_STEPS][prog].append(
            (s % BAR_STEPS, int(n.pitch), d, int(n.velocity)))

    ids = [BOS]
    out_bar, prev_bar = 0, None
    for b in sorted(bars):
        n_bar_tokens = 1 if prev_bar is None else min(b - prev_bar,
                                                      MAX_EMPTY_BARS + 1)
        for _ in range(n_bar_tokens):
            if with_control and out_bar % CHUNK_BARS == 0:
                ids += _control_tokens(bars, b, CHUNK_BARS)
            ids.append(BAR_ID)
            out_bar += 1
        prev_bar = b

        # 楽器の並び順は固定 (ドラムを最後に置くと構造が読みやすい)
        for prog in sorted(bars[b], key=lambda p: (p == DRUM_PROGRAM, p)):
            notes = sorted(bars[b][prog], key=lambda x: (x[0], -x[1]))
            ids.append(INST_IDS[prog if prog < DRUM_PROGRAM else 128])
            last_pos, last_dur, last_vel = -1, None, None
            for pos, pitch, dur, vel in notes:
                if pos != last_pos:
                    ids.append(POS_IDS[pos])
                    last_pos = pos
                ids.append(PITCH_IDS[pitch])
                # DUR/VEL は前の音から変わったときだけ置く。
                # 種類ごとにIDの範囲が分かれているので、省いても
                # 読み取り側は迷わない。
                if dur != last_dur:
                    ids.append(DUR_IDS[dur - 1])
                    last_dur = dur
                vb = _vel_bin(vel)
                if vb != last_vel:
                    ids.append(VEL_IDS[vb])
                    last_vel = vb

    ids.append(EOS)
    return ids if len(ids) > 64 else []


def _control_tokens(bars, start_bar, span):
    chunk = [n for b in range(start_bar, start_bar + span)
             for prog, ns in bars.get(b, {}).items() if prog != DRUM_PROGRAM
             for n in ns]
    if not chunk:
        return [KEY_IDS[0], MODE_IDS[0], DENS_IDS[1], REG_IDS[1]]
    pitches = [n[1] for n in chunk]
    durs = [n[2] for n in chunk]
    key, is_min = estimate_key(pitches, durs)
    return [KEY_IDS[key], MODE_IDS[1 if is_min else 0],
            DENS_IDS[_density_level(len(chunk) / span)],
            REG_IDS[_register_level(float(np.mean(pitches)))]]


def merge_overlaps(notes):
    """
    同じ音高が重なっているノートを1つにまとめる.

    生成結果には同じ拍で同じ音高が複数回現れることがある。そのまま
    MIDIに書くと note_on と note_off の対応が崩れ、音源側で音が
    止まらなくなる (実際に2.3秒の曲が14時間分レンダリングされた)。
    重なりは1つの長いノートに統合する。
    """
    if not notes:
        return notes
    by_pitch = {}
    for n in notes:
        by_pitch.setdefault(n.pitch, []).append(n)
    out = []
    for pitch, group in by_pitch.items():
        group.sort(key=lambda n: n.start)
        cur = group[0]
        for nxt in group[1:]:
            if nxt.start < cur.end - 1e-6:      # 重なっている
                cur.end = max(cur.end, nxt.end)
                cur.velocity = max(cur.velocity, nxt.velocity)
            else:
                out.append(cur)
                cur = nxt
        out.append(cur)
    out.sort(key=lambda n: (n.start, n.pitch))
    return out


def decode_tokens(ids, out_path: str, bpm: float = 110.0):
    """トークン列を GM マルチトラック MIDI として書き出す."""
    step = (60.0 / bpm) / STEPS_PER_BEAT
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    insts: dict[int, pretty_midi.Instrument] = {}

    bar, pos, cur_prog = -1, 0, None
    # DUR/VEL は省略されうるので、直前の値を「今の既定値」として持ち回る。
    # 楽器や小節が変わったら忘れる (書き出し側と同じ規則)。
    DEF_DUR, DEF_VEL = 1, N_VEL_BINS // 2
    pending, cur_dur, cur_vel = None, DEF_DUR, DEF_VEL

    def flush():
        """溜めている音を書き出す. DUR/VEL は今の既定値を使う."""
        nonlocal pending
        if pending is None or cur_prog is None:
            pending = None
            return
        if cur_prog not in insts:
            is_drum = cur_prog >= DRUM_PROGRAM
            insts[cur_prog] = pretty_midi.Instrument(
                program=0 if is_drum else cur_prog, is_drum=is_drum,
                name=program_name(cur_prog))
        v = int((cur_vel + 0.5) * 128 / N_VEL_BINS)
        a = max(0, bar) * BAR_STEPS + pos
        insts[cur_prog].notes.append(pretty_midi.Note(
            velocity=int(np.clip(v, 1, 127)), pitch=int(pending),
            start=a * step, end=max((a + cur_dur) * step, a * step + 0.03)))
        pending = None

    for i in ids:
        t = ID2TOK.get(int(i), "PAD")
        if t == "BAR":
            flush(); bar += 1; pos = 0; cur_prog = None
            cur_dur, cur_vel = DEF_DUR, DEF_VEL
        elif t == "INST_DRUM":
            flush(); cur_prog = DRUM_PROGRAM; pos = 0
            cur_dur, cur_vel = DEF_DUR, DEF_VEL
        elif t.startswith("INST_"):
            flush(); cur_prog = int(t[5:]); pos = 0
            cur_dur, cur_vel = DEF_DUR, DEF_VEL
        elif t.startswith("POS_"):
            flush(); pos = int(t[4:])
        elif t.startswith("PITCH_"):
            flush(); pending = int(t[6:])
        elif t.startswith("DUR_"):
            cur_dur = int(t[4:])       # 溜めている音に効く
        elif t.startswith("VEL_"):
            cur_vel = int(t[4:])
        elif t == "EOS":
            break
    flush()

    for inst in insts.values():
        inst.notes = merge_overlaps(inst.notes)
        if inst.notes:
            pm.instruments.append(inst)
    if not pm.instruments:
        return None
    pm.write(out_path)
    return out_path


def summary(ids):
    """生成結果の概要 (音数, 小節数, 使われた楽器)."""
    n_notes = sum(1 for i in ids if PITCH_ID_MIN <= int(i) <= PITCH_ID_MAX)
    n_bars = sum(1 for i in ids if int(i) == BAR_ID)
    progs = sorted({INST_IDS.index(int(i)) for i in ids
                    if INST_ID_MIN <= int(i) <= INST_ID_MAX})
    return n_notes, n_bars, progs
