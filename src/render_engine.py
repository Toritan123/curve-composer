"""
MIDI -> 音声 の変換エンジンを選ぶ層.

2つの方式を持つ:

  fluidsynth : サウンドフォント(.sf2/.sf3)を使う本格的な音源。
               GMの128音色とドラムキットを正しく鳴らせるので、
               マルチトラックの曲はこちらでないと意味を成さない。

  builtin    : src/synth.py の自前シンセ。追加インストールが一切要らない。
               音色は7種類だけなので、単一楽器の曲向け。

既定は「fluidsynthとサウンドフォントが揃っていれば使い、なければ自前」。
これで依存を増やさずに、環境が整っている人には良い音を出せる。
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess

# サウンドフォントを探す場所 (先に見つかったものを使う)
SF_SEARCH = [
    "soundfonts/*.sf3", "soundfonts/*.sf2",
    os.path.expanduser("~/Library/Audio/Sounds/Banks/*.sf2"),
    "/usr/local/share/sounds/sf2/*.sf2",
    "/opt/homebrew/share/sounds/sf2/*.sf2",
    "/usr/share/sounds/sf2/*.sf2",
]


def find_soundfont(explicit: str | None = None) -> str | None:
    """使えるサウンドフォントのパスを返す. 見つからなければ None."""
    if explicit:
        return explicit if os.path.exists(explicit) else None
    for pat in SF_SEARCH:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    return None


def have_fluidsynth() -> bool:
    return shutil.which("fluidsynth") is not None


def choose_engine(engine: str = "auto", soundfont: str | None = None):
    """
    (engine名, サウンドフォントのパス) を決める.

    auto: fluidsynth と サウンドフォントが両方あれば fluidsynth、なければ builtin
    """
    sf = find_soundfont(soundfont)
    if engine == "fluidsynth":
        if not have_fluidsynth():
            raise SystemExit("[!] fluidsynth が見つかりません。"
                             "`brew install fluid-synth` または --engine builtin")
        if not sf:
            raise SystemExit("[!] サウンドフォントが見つかりません。"
                             "soundfonts/ に .sf2/.sf3 を置くか --soundfont で指定、"
                             "または --engine builtin")
        return "fluidsynth", sf
    if engine == "builtin":
        return "builtin", None
    # auto
    if have_fluidsynth() and sf:
        return "fluidsynth", sf
    return "builtin", None


def render_with_fluidsynth(midi_path: str, wav_path: str, soundfont: str,
                           sr: int = 44100, gain: float = 0.7,
                           reverb: bool = True) -> str:
    cmd = ["fluidsynth", "-ni", "-F", wav_path, "-r", str(sr), "-g", str(gain),
           "-o", "synth.reverb.active=" + ("yes" if reverb else "no"),
           soundfont, midi_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(wav_path):
        raise RuntimeError(f"fluidsynth に失敗しました: {r.stderr.strip()[:200]}")
    return wav_path


def render(midi_path: str, wav_path: str, engine: str = "auto",
           soundfont: str | None = None, timbre: str = "piano",
           sr: int = 44100, reverb: float = 0.25, stereo: bool = True) -> tuple[str, str]:
    """
    MIDIを音声にする. 戻り値: (出力パス, 使ったエンジン名)
    """
    eng, sf = choose_engine(engine, soundfont)
    if eng == "fluidsynth":
        render_with_fluidsynth(midi_path, wav_path, sf, sr=sr,
                               reverb=reverb > 0)
        return wav_path, f"fluidsynth ({os.path.basename(sf)})"
    from src.synth import midi_file_to_wav
    midi_file_to_wav(midi_path, wav_path, timbre=timbre, sr=sr,
                     reverb=reverb, stereo=stereo)
    return wav_path, f"builtin ({timbre})"
