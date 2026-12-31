"""学習データの水増し: 曲をまるごと移調する."""
import numpy as np

from .tokenizer_gm import (
    DRUM_PROGRAM, INST_IDS, KEY_IDS, PITCH_ID_MAX, PITCH_ID_MIN, VOCAB_SIZE,
)

LOOKBACK = 256        # 窓の先頭で鳴っている楽器を知るために、手前も読む長さ

_IS_INST = np.zeros(VOCAB_SIZE, dtype=bool)
_IS_INST[INST_IDS] = True
_DRUM = INST_IDS[DRUM_PROGRAM]
_KEY_OF = np.full(VOCAB_SIZE, -1, dtype=np.int64)
_KEY_OF[KEY_IDS] = np.arange(12)
_KEYS = np.asarray(KEY_IDS, dtype=np.int64)


def transpose_windows(ids: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """
    ids (行 × (LOOKBACK + 窓)) の各行を shifts 半音だけ移調し、窓だけを返す.

    ドラムの音高は打楽器の種類なので動かさない。調の印 (KEY) は一緒に
    動かす。楽器が分からない音がある行と、音域をはみ出す行は元のまま返す。
    """
    rows, cols = ids.shape
    at = np.where(_IS_INST[ids], np.arange(cols)[None, :], -1)
    at = np.maximum.accumulate(at, axis=1)[:, LOOKBACK:]
    win = ids[:, LOOKBACK:]
    inst = np.where(at >= 0, ids[np.arange(rows)[:, None], np.maximum(at, 0)], -1)
    pitch = (win >= PITCH_ID_MIN) & (win <= PITCH_ID_MAX)
    moved = win + shifts[:, None]
    tonal = pitch & (inst != _DRUM)
    bad = (pitch & (inst < 0)) | (
        tonal & ((moved < PITCH_ID_MIN) | (moved > PITCH_ID_MAX)))
    k = np.where(bad.any(axis=1), 0, shifts)[:, None]
    out = np.where(tonal, win + k, win)
    key = _KEY_OF[win]
    return np.where(key >= 0, _KEYS[(key + k) % 12], out)
