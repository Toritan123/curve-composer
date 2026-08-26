"""
MIDI <-> トークン列 の変換 (REMI方式 + 制御トークン).

■ なぜこの表現なのか
  単純に「n ステップ進む」という表現だと、モデルは「今が小節の何拍目か」を
  自力で数え続けねばならず、リズムがすぐ崩れる。
  そこで音楽の構造をそのままトークンにする:

      BAR            小節の始まり
      POS_k          小節内の位置 (16分音符グリッド)
      PITCH_p        音高
      DUR_d          長さ (グリッド単位)
      VEL_v          強さ (バケット)

  さらに曲頭に「制御トークン」を置き、生成時に指定できるようにする:

      KEY_c          主音 (0=C, 1=C#, ... 11=B)
      MODE_m         長調 / 短調
      DENS_d         音の密度 (静か <-> 賑やか)
      REG_r          音域 (低い <-> 高い)

  例:
    BOS KEY_0 MODE_maj DENS_2 REG_1 BAR POS_0 PITCH_60 DUR_4 VEL_5
        POS_4 PITCH_64 DUR_4 VEL_5 BAR ... EOS

■ 時間の量子化について
  固定BPMを仮定せず、pretty_midi が返す「拍の時刻」を使ってグリッドを作る。
  これによりテンポ変化のある曲でも拍が正しく揃う。
"""
from __future__ import annotations

import numpy as np
import pretty_midi

# --- 量子化の設定 ---------------------------------------------------------
STEPS_PER_BEAT = 4      # 1拍を4分割 = 16分音符グリッド
BEATS_PER_BAR = 4       # 4/4拍子として扱う
BAR_STEPS = STEPS_PER_BEAT * BEATS_PER_BAR   # 1小節 = 16グリッド
MAX_BAR_STEPS = BAR_STEPS
MAX_DUR = 32            # 音の最大長 (グリッド)
N_VEL_BINS = 8          # 強さを何段階に量子化するか
MAX_EMPTY_BARS = 2      # 無音小節が続く場合の上限 (連続する空白を圧縮)
CHUNK_BARS = 8          # 何小節ごとに制御トークンを挿入するか

N_DENSITY = 4           # 密度のレベル数
N_REGISTER = 4          # 音域のレベル数

# --- 特殊トークン ---------------------------------------------------------
PAD, BOS, EOS = 0, 1, 2
_SPECIAL = ["PAD", "BOS", "EOS"]


def build_vocab():
    """トークン文字列 <-> 整数ID の辞書を作る."""
    toks = list(_SPECIAL)
    toks += ["BAR"]
    toks += [f"POS_{i}" for i in range(MAX_BAR_STEPS)]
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
POS_IDS = [TOK2ID[f"POS_{i}"] for i in range(MAX_BAR_STEPS)]
PITCH_IDS = [TOK2ID[f"PITCH_{p}"] for p in range(128)]
DUR_IDS = [TOK2ID[f"DUR_{d}"] for d in range(1, MAX_DUR + 1)]
VEL_IDS = [TOK2ID[f"VEL_{v}"] for v in range(N_VEL_BINS)]
KEY_IDS = [TOK2ID[f"KEY_{k}"] for k in range(12)]
MODE_IDS = [TOK2ID["MODE_maj"], TOK2ID["MODE_min"]]
DENS_IDS = [TOK2ID[f"DENS_{d}"] for d in range(N_DENSITY)]
REG_IDS = [TOK2ID[f"REG_{r}"] for r in range(N_REGISTER)]

PITCH_ID_MIN, PITCH_ID_MAX = PITCH_IDS[0], PITCH_IDS[-1]

# 音階 (主音からの半音) — 生成時の調性制御に使う
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)   # 自然的短音階
MINOR_EXTRA = (11,)                     # 和声的短音階の導音 (許容)


# --- 調の推定 (Krumhansl-Schmuckler) --------------------------------------
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52,
                      5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54,
                      4.75, 3.98, 2.69, 3.34, 3.17])


def estimate_key(pitches, durations=None):
    """音高の分布から主音と旋法を推定する. 戻り値: (key 0-11, is_minor)."""
    hist = np.zeros(12)
    if durations is None:
        for p in pitches:
            hist[p % 12] += 1.0
    else:
        for p, d in zip(pitches, durations):
            hist[p % 12] += float(d)
    if hist.sum() <= 0:
        return 0, False
    hist = hist / hist.sum()

    best, best_score = (0, False), -1e9
    for k in range(12):
        rot = np.roll(hist, -k)
        for is_min, prof in ((False, _KS_MAJOR), (True, _KS_MINOR)):
            # 相関係数で一致度を測る
            a = rot - rot.mean()
            b = prof - prof.mean()
            denom = np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9
            score = float((a * b).sum() / denom)
            if score > best_score:
                best_score, best = score, (k, is_min)
    return best


def scale_pitch_classes(key: int, is_minor: bool, allow_extra=True):
    """指定した調に属する音高クラス(0-11)の集合を返す."""
    base = MINOR_SCALE if is_minor else MAJOR_SCALE
    pcs = {(key + i) % 12 for i in base}
    if is_minor and allow_extra:
        pcs |= {(key + i) % 12 for i in MINOR_EXTRA}
    return pcs


# --- グリッド生成 ---------------------------------------------------------
def build_grid(pm: pretty_midi.PrettyMIDI):
    """
    拍の時刻から16分音符グリッドの時刻配列を作る. 失敗時は None.

    注意: MIDIの拍子記号は当てにしない (POP909では大半が誤った値だった).
    小節は常に BAR_STEPS グリッド固定とし、位置合わせは _best_bar_phase で行う。
    """
    beats = pm.get_beats()
    if len(beats) < 2:
        return None

    # テンポの正規化:
    # MIDIによっては拍が半分/倍の速さで検出される (POP909では60BPM前後が頻出).
    # 拍の間隔が常識的な範囲 (約80-170 BPM) に入るよう2倍/半分に補正する。
    for _ in range(3):
        step = float(np.median(np.diff(beats)))
        if step > 0.75:            # 遅すぎる -> 拍を倍に細かくする
            mid = (beats[:-1] + beats[1:]) / 2.0
            beats = np.sort(np.concatenate([beats, mid]))
        elif step < 0.35:          # 速すぎる -> 1つおきに間引く
            beats = beats[::2]
        else:
            break
    if len(beats) < 2:
        return None

    # 各拍を STEPS_PER_BEAT 個に線形補間して細かいグリッドにする
    grid = np.empty((len(beats) - 1) * STEPS_PER_BEAT + 1, dtype=np.float64)
    for s in range(STEPS_PER_BEAT):
        grid[s:-1:STEPS_PER_BEAT] = (
            beats[:-1] + (beats[1:] - beats[:-1]) * s / STEPS_PER_BEAT)
    grid[-1] = beats[-1]

    # 最後の拍より後ろにある音は、そのままだと全部グリッド終端に丸められ、
    # 同じ位置・同じ音高のノートが重複してしまう (音源側で音が止まらなくなる)。
    # 数拍ぶん先までグリッドを延ばして、終端での押し潰しを防ぐ。
    step = float(np.median(np.diff(grid)))
    if step > 0:
        tail = grid[-1] + step * np.arange(1, STEPS_PER_BEAT * 8 + 1)
        grid = np.concatenate([grid, tail])
    return grid


def best_bar_phase(onsets: np.ndarray, n_grid: int) -> int:
    """
    小節線をどこに置くと音楽的に自然かを決める.

    音の鳴り始めは小節の頭(1拍目)に集まりやすい。そこで小節線の位置を
    0..BAR_STEPS-1 までずらして試し、1拍目に最も多くの音が来る位相を選ぶ。
    """
    if len(onsets) == 0:
        return 0
    # 各グリッド位置における音の数
    counts = np.bincount(onsets % BAR_STEPS, minlength=BAR_STEPS)
    # 強拍(1拍目と3拍目)を重視した重み
    w = np.zeros(BAR_STEPS)
    w[0] = 1.0
    if BAR_STEPS >= 8:
        w[BAR_STEPS // 2] = 0.5
    score = [float(np.dot(np.roll(counts, -ph), w)) for ph in range(BAR_STEPS)]
    return int(np.argmax(score))


def _vel_bin(v: int) -> int:
    return int(np.clip(v * N_VEL_BINS // 128, 0, N_VEL_BINS - 1))


def _density_level(notes_per_bar: float) -> int:
    # 1小節あたりの音数 -> 4段階
    for i, th in enumerate((3.0, 7.0, 13.0)):
        if notes_per_bar < th:
            return i
    return N_DENSITY - 1


def _register_level(mean_pitch: float) -> int:
    for i, th in enumerate((52.0, 60.0, 68.0)):
        if mean_pitch < th:
            return i
    return N_REGISTER - 1


# 旧名 (他モジュールが参照している場合のため)
_build_grid = build_grid
_best_bar_phase = best_bar_phase


# --- エンコード: MIDI -> トークンID列 --------------------------------------
def encode_midi(path: str, with_control: bool = True) -> list[int]:
    """1つのMIDIファイルをトークンID列に変換する. 失敗時は空リスト."""
    try:
        pm = pretty_midi.PrettyMIDI(path)
    except Exception:
        return []

    grid = build_grid(pm)
    if grid is None:
        return []

    # 全楽器(ドラム以外)の音を1本の列にまとめる
    raw = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            raw.append((n.start, n.end, n.pitch, n.velocity))
    if len(raw) < 16:
        return []

    # 時刻 -> 最も近いグリッド番号
    starts = np.array([r[0] for r in raw])
    ends = np.array([r[1] for r in raw])
    def nearest_grid(times):
        """各時刻を最も近いグリッド番号に丸める."""
        idx = np.clip(np.searchsorted(grid, times), 0, len(grid) - 1)
        left = np.clip(idx - 1, 0, len(grid) - 1)
        # searchsorted は右隣を返すので、左隣の方が近ければそちらを採用
        use_left = np.abs(grid[left] - times) < np.abs(grid[idx] - times)
        return np.where(use_left, left, idx)

    si = nearest_grid(starts)
    ei = nearest_grid(ends)

    # 小節線の位相を決めてから、その分だけグリッドをずらす
    phase = best_bar_phase(si, len(grid))

    # 位相ぶん戻すと曲頭の音が負の位置になるので、全体を1小節後ろへずらす。
    # (小節内での位置は変わらないまま、音を1つも捨てずに済む)
    notes = []
    for k in range(len(raw)):
        s = int(si[k]) - phase + BAR_STEPS
        d = int(max(1, min(int(ei[k]) - int(si[k]), MAX_DUR)))
        notes.append((s, int(raw[k][2]), d, int(raw[k][3])))
    if len(notes) < 16:
        return []
    notes.sort(key=lambda x: (x[0], -x[1]))  # 同時刻は高い音から

    # --- 小節ごとにまとめる ---
    bars: dict[int, list] = {}
    for start, pitch, dur, vel in notes:
        bars.setdefault(start // BAR_STEPS, []).append((start, pitch, dur, vel))

    ids = [BOS]
    out_bar = 0          # 出力側の小節番号 (空白圧縮後)
    prev_bar = None
    last_pos = -1

    for b in sorted(bars):
        # 空の小節は MAX_EMPTY_BARS 個までに圧縮する
        n_bar_tokens = 1 if prev_bar is None else min(b - prev_bar,
                                                      MAX_EMPTY_BARS + 1)
        for _ in range(n_bar_tokens):
            # チャンクの先頭では制御トークンを出す
            if with_control and out_bar % CHUNK_BARS == 0:
                ids += _control_tokens(bars, b, CHUNK_BARS)
            ids.append(BAR_ID)
            out_bar += 1
        prev_bar = b
        last_pos = -1

        for start, pitch, dur, vel in bars[b]:
            pos = start % BAR_STEPS
            if pos != last_pos:        # 和音は POS を繰り返さない
                ids.append(POS_IDS[pos])
                last_pos = pos
            ids.append(PITCH_IDS[pitch])
            ids.append(DUR_IDS[dur - 1])
            ids.append(VEL_IDS[_vel_bin(vel)])

    ids.append(EOS)
    return ids if len(ids) > 32 else []


def _control_tokens(bars: dict, start_bar: int, span: int) -> list[int]:
    """start_bar から span 小節ぶんの内容を見て、制御トークンを作る."""
    chunk = [n for b in range(start_bar, start_bar + span)
             for n in bars.get(b, [])]
    if not chunk:
        return [KEY_IDS[0], MODE_IDS[0], DENS_IDS[0], REG_IDS[1]]
    pitches = [n[1] for n in chunk]
    durs = [n[2] for n in chunk]
    key, is_min = estimate_key(pitches, durs)
    return [KEY_IDS[key],
            MODE_IDS[1 if is_min else 0],
            DENS_IDS[_density_level(len(chunk) / span)],
            REG_IDS[_register_level(float(np.mean(pitches)))]]


# --- デコード: トークンID列 -> MIDI ----------------------------------------
def decode_tokens(ids, out_path: str, bpm: float = 100.0,
                  program: int = 0, bar_steps: int = BAR_STEPS):
    """
    トークンID列をMIDIファイルに書き出す.
    bar_steps: 1小節のグリッド数 (4/4拍子なら16)
    """
    step_sec = (60.0 / bpm) / STEPS_PER_BEAT
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    inst = pretty_midi.Instrument(program=program)

    bar = -1
    pos = 0
    pending_pitch = None
    pending_dur = 1

    def flush(vel_bin=None):
        nonlocal pending_pitch, pending_dur
        if pending_pitch is None:
            return
        v = 80 if vel_bin is None else int((vel_bin + 0.5) * 128 / N_VEL_BINS)
        abs_step = max(0, bar) * bar_steps + pos
        st = abs_step * step_sec
        en = (abs_step + pending_dur) * step_sec
        inst.notes.append(pretty_midi.Note(
            velocity=int(np.clip(v, 1, 127)), pitch=int(pending_pitch),
            start=st, end=max(en, st + 0.03)))
        pending_pitch = None
        pending_dur = 1

    for i in ids:
        t = ID2TOK.get(int(i), "PAD")
        if t == "BAR":
            flush(); bar += 1; pos = 0
        elif t.startswith("POS_"):
            flush(); pos = int(t[4:])
        elif t.startswith("PITCH_"):
            flush(); pending_pitch = int(t[6:]); pending_dur = 1
        elif t.startswith("DUR_"):
            pending_dur = int(t[4:])
        elif t.startswith("VEL_"):
            flush(int(t[4:]))
        elif t == "EOS":
            break
    flush()

    from src.tokenizer_gm import merge_overlaps
    inst.notes = merge_overlaps(inst.notes)
    pm.instruments.append(inst)
    if not inst.notes:
        return None
    pm.write(out_path)
    return out_path


def tokens_to_notes_summary(ids):
    """生成結果の簡単な統計 (音数, 小節数)."""
    n_notes = sum(1 for i in ids if PITCH_ID_MIN <= int(i) <= PITCH_ID_MAX)
    n_bars = sum(1 for i in ids if int(i) == BAR_ID)
    return n_notes, n_bars
