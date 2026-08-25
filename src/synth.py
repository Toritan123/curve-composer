"""
自前のソフトシンセ: MIDI -> WAV を numpy だけで行う.

fluidsynth もサウンドフォント(.sf2)も不要。追加インストールなしで音が出る。

音の作り方:
  - 各音を「倍音の重ね合わせ + 減衰エンベロープ」で合成する
  - ピアノらしさのために、高い倍音ほど速く減衰させ、わずかな
    インハーモニシティ(弦の硬さによる倍音のズレ)を加える
  - 打鍵ノイズ(アタック transient)を少量混ぜる
  - 最後に簡易リバーブ(残響)とソフトクリップで仕上げる
"""
from __future__ import annotations

import wave
from dataclasses import dataclass

import numpy as np

SR = 44100  # サンプリングレート


# --------------------------------------------------------------------------
# 音色定義
# --------------------------------------------------------------------------
@dataclass
class Timbre:
    name: str
    n_harmonics: int = 12
    harm_rolloff: float = 1.2      # 倍音の減り方 (大きい=丸い音)
    decay: float = 1.6             # 減衰の速さ (大きい=短い音)
    harm_decay_spread: float = 0.6  # 高い倍音がどれだけ速く減衰するか
    attack: float = 0.004          # アタック時間 (秒)
    release: float = 0.08          # リリース時間 (秒)
    inharmonicity: float = 4e-4    # 弦の硬さ (ピアノらしさ)
    noise: float = 0.03            # 打鍵ノイズの量
    sustain_level: float = 0.0     # 鍵盤を押している間の持続量 (0=減衰のみ)
    odd_bias: float = 0.0          # 奇数倍音の強調 (クラリネット/矩形波っぽさ)
    detune: float = 0.0            # ユニゾンのわずかなズレ (厚み)


TIMBRES = {
    # 減衰系 (打鍵したら減衰していく)
    "piano":   Timbre("piano",   n_harmonics=14, harm_rolloff=1.15, decay=1.4,
                      harm_decay_spread=0.75, inharmonicity=4e-4, noise=0.035),
    "epiano":  Timbre("epiano",  n_harmonics=8,  harm_rolloff=1.8,  decay=1.1,
                      harm_decay_spread=0.9,  inharmonicity=1e-4, noise=0.02),
    "pluck":   Timbre("pluck",   n_harmonics=16, harm_rolloff=1.0,  decay=3.2,
                      harm_decay_spread=1.0,  inharmonicity=2e-4, noise=0.05),
    "bell":    Timbre("bell",    n_harmonics=10, harm_rolloff=0.9,  decay=0.7,
                      harm_decay_spread=0.35, inharmonicity=3e-3, noise=0.01),
    # 持続系 (押している間 鳴り続ける)
    "strings": Timbre("strings", n_harmonics=14, harm_rolloff=1.3,  decay=0.25,
                      harm_decay_spread=0.2, attack=0.09, release=0.22,
                      inharmonicity=0.0, noise=0.006, sustain_level=0.85,
                      detune=0.004),
    "organ":   Timbre("organ",   n_harmonics=9,  harm_rolloff=1.0,  decay=0.05,
                      harm_decay_spread=0.05, attack=0.012, release=0.06,
                      inharmonicity=0.0, noise=0.0, sustain_level=0.95,
                      odd_bias=0.35),
    "pad":     Timbre("pad",     n_harmonics=12, harm_rolloff=1.6,  decay=0.15,
                      harm_decay_spread=0.25, attack=0.35, release=0.5,
                      inharmonicity=0.0, noise=0.004, sustain_level=0.9,
                      detune=0.007),
}

DEFAULT_TIMBRE = "piano"


def midi_to_hz(pitch: int) -> float:
    return 440.0 * (2.0 ** ((pitch - 69) / 12.0))


# --------------------------------------------------------------------------
# 1音の合成
# --------------------------------------------------------------------------
def render_note(pitch: int, dur: float, velocity: int, tb: Timbre,
                sr: int = SR) -> np.ndarray:
    """1つの音の波形を作る (モノラル float32)."""
    dur = max(0.02, float(dur))
    total = dur + tb.release
    n = int(total * sr)
    if n <= 1:
        return np.zeros(1, dtype=np.float32)

    t = np.arange(n, dtype=np.float32) / sr
    f0 = midi_to_hz(pitch)
    vel = np.clip(velocity / 127.0, 0.05, 1.0)

    # 強く弾くほど明るい音になる (倍音が増える)
    brightness = 0.55 + 0.75 * vel
    out = np.zeros(n, dtype=np.float32)

    # ナイキスト周波数を超える倍音は出さない (エイリアシング防止)
    for k in range(1, tb.n_harmonics + 1):
        # インハーモニシティ: 高次倍音ほど理論値より高くズレる
        fk = f0 * k * np.sqrt(1.0 + tb.inharmonicity * k * k)
        if fk >= sr * 0.48:
            break

        amp = brightness ** (k - 1) / (k ** tb.harm_rolloff)
        if tb.odd_bias and k % 2 == 1:
            amp *= (1.0 + tb.odd_bias)

        # 倍音ごとの減衰: 高い倍音ほど速く消える
        rate = tb.decay * (k ** tb.harm_decay_spread)
        env_h = np.exp(-rate * t)
        if tb.sustain_level > 0:
            env_h = tb.sustain_level + (1.0 - tb.sustain_level) * env_h

        phase = np.float32(2 * np.pi) * fk * t + np.float32(np.random.uniform(0, 2 * np.pi))
        wave_k = np.sin(phase, dtype=np.float32) * np.float32(amp)

        if tb.detune:
            # わずかにズラした音を重ねて厚みを出す
            fk2 = fk * (1.0 + tb.detune)
            if fk2 < sr * 0.48:
                wave_k += np.sin(np.float32(2 * np.pi) * fk2 * t,
                                 dtype=np.float32) * np.float32(amp * 0.7)
                wave_k *= np.float32(0.65)

        out += wave_k * env_h.astype(np.float32)

    # 打鍵ノイズ (アタックの「コツッ」という成分)
    if tb.noise > 0:
        nl = max(1, int(0.012 * sr))
        noise = np.random.randn(nl).astype(np.float32)
        noise *= np.exp(-np.linspace(0, 7, nl, dtype=np.float32))
        out[:nl] += noise * np.float32(tb.noise * vel)

    # 全体のエンベロープ (アタック / 発音中 / リリース)
    env = np.ones(n, dtype=np.float32)
    a = max(1, int(tb.attack * sr))
    if a < n:
        env[:a] = np.linspace(0.0, 1.0, a, dtype=np.float32) ** 0.6
    rel_start = int(dur * sr)
    if rel_start < n:
        rl = n - rel_start
        env[rel_start:] *= np.linspace(1.0, 0.0, rl, dtype=np.float32) ** 1.8

    out *= env * np.float32(vel)
    return out.astype(np.float32)


# --------------------------------------------------------------------------
# リバーブ (FFT畳み込み)
# --------------------------------------------------------------------------
def _impulse_response(seconds: float = 1.6, sr: int = SR,
                      seed: int = 0) -> np.ndarray:
    """指数減衰するノイズ = 簡易的な部屋の残響."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    ir = rng.standard_normal(n).astype(np.float32)
    ir *= np.exp(-np.linspace(0.0, 6.5, n, dtype=np.float32))
    # 初期反射が来るまでの無音
    pre = int(0.02 * sr)
    ir[:pre] *= np.linspace(0, 1, pre, dtype=np.float32)
    ir /= (np.sqrt(np.sum(ir ** 2)) + 1e-9)
    return ir


def _fft_convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    n = len(x) + len(h) - 1
    nfft = 1 << (n - 1).bit_length()
    X = np.fft.rfft(x, nfft)
    H = np.fft.rfft(h, nfft)
    y = np.fft.irfft(X * H, nfft)[:n]
    return y[:len(x)].astype(np.float32)


def apply_reverb(x: np.ndarray, amount: float = 0.25,
                 sr: int = SR, seed: int = 0) -> np.ndarray:
    if amount <= 0:
        return x
    ir = _impulse_response(sr=sr, seed=seed)
    wet = _fft_convolve(x, ir)
    m = np.max(np.abs(wet))
    if m > 1e-9:
        wet /= m
        wet *= np.max(np.abs(x)) + 1e-9
    return (1.0 - amount) * x + amount * wet


# --------------------------------------------------------------------------
# MIDI 全体を音にする
# --------------------------------------------------------------------------
def render_notes(notes, timbre: str = DEFAULT_TIMBRE, sr: int = SR,
                 reverb: float = 0.25, stereo: bool = True,
                 tail: float = 1.8, progress: bool = False) -> np.ndarray:
    """
    notes: (start_sec, end_sec, pitch, velocity) のリスト
    戻り値: float32 波形. stereo=True なら shape (n, 2)
    """
    tb = TIMBRES.get(timbre, TIMBRES[DEFAULT_TIMBRE])
    if not notes:
        return np.zeros((1, 2) if stereo else 1, dtype=np.float32)

    end = max(n[1] for n in notes) + tail
    total = int(end * sr) + 1
    buf = np.zeros(total, dtype=np.float32)

    # 同じ (音高, 長さ, 強さ) の音は使い回して高速化
    cache: dict[tuple, np.ndarray] = {}
    for i, (s, e, p, v) in enumerate(notes):
        dur = max(0.02, e - s)
        key = (int(p), round(dur, 2), int(v) // 12)
        w = cache.get(key)
        if w is None:
            w = render_note(int(p), round(dur, 2), int(v), tb, sr)
            cache[key] = w
        a = int(s * sr)
        b = min(a + len(w), total)
        if b > a:
            buf[a:b] += w[:b - a]
        if progress and i % 500 == 0 and i:
            print(f"    ...{i}/{len(notes)} 音")

    # 正規化 + ソフトクリップ (歪まないように滑らかに頭打ち)
    m = np.max(np.abs(buf))
    if m > 1e-9:
        buf /= m
    buf = np.tanh(buf * 1.4) / np.tanh(1.4)

    if stereo:
        # 左右でわずかに残響を変えて広がりを出す
        left = apply_reverb(buf, reverb, sr, seed=1)
        right = apply_reverb(buf, reverb, sr, seed=2)
        out = np.stack([left, right], axis=1)
    else:
        out = apply_reverb(buf, reverb, sr, seed=1)

    m = np.max(np.abs(out))
    if m > 1e-9:
        out = out / m * 0.89  # ヘッドルームを残す
    return out.astype(np.float32)


def write_wav(path: str, audio: np.ndarray, sr: int = SR):
    """float32 波形を 16bit WAV として書き出す (標準ライブラリのみ)."""
    a = np.clip(audio, -1.0, 1.0)
    pcm = (a * 32767.0).astype("<i2")
    ch = 2 if (pcm.ndim == 2 and pcm.shape[1] == 2) else 1
    with wave.open(path, "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def midi_file_to_wav(midi_path: str, wav_path: str, timbre: str = DEFAULT_TIMBRE,
                     sr: int = SR, reverb: float = 0.25, stereo: bool = True,
                     progress: bool = False) -> str:
    """MIDIファイルを読んで WAV に変換する."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(midi_path)
    notes = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            notes.append((n.start, n.end, n.pitch, n.velocity))
    audio = render_notes(notes, timbre=timbre, sr=sr, reverb=reverb,
                         stereo=stereo, progress=progress)
    return write_wav(wav_path, audio, sr)
