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


def midi_duration(midi_path: str) -> float:
    """MIDIの長さ(秒). 読めなければ 0."""
    try:
        import pretty_midi
        return float(pretty_midi.PrettyMIDI(midi_path).get_end_time())
    except Exception:
        return 0.0


def render_with_fluidsynth(midi_path: str, wav_path: str, soundfont: str,
                           sr: int = 44100, gain: float = 0.7,
                           reverb: bool = True) -> str:
    cmd = ["fluidsynth", "-ni", "-F", wav_path, "-r", str(sr), "-g", str(gain),
           "-o", "synth.reverb.active=" + ("yes" if reverb else "no"),
           soundfont, midi_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(wav_path):
        raise RuntimeError(f"fluidsynth に失敗しました: {r.stderr.strip()[:200]}")

    # 音が止まらないMIDI (同じ音高の重なりなど) を渡すと、音源は曲の長さを
    # はるかに超えて鳴らし続けることがある。実際に2.3秒の曲から8.8GBの
    # WAVが出てディスクを使い切った。曲の長さから見て明らかに過大なら捨てる。
    dur = midi_duration(midi_path)
    if dur > 0:
        expected = (dur + 5.0) * sr * 2 * 2      # ステレオ16bit + 余韻
        actual = os.path.getsize(wav_path)
        if actual > expected * 3:
            os.remove(wav_path)
            raise RuntimeError(
                f"音源の出力が異常に長くなりました "
                f"(曲{dur:.1f}秒に対し {actual/1e6:.0f}MB)。"
                f"音が止まらないMIDIの可能性があります。")
    return wav_path


def to_mp3(wav_path: str, keep_wav: bool = False) -> str | None:
    """
    WAVをMP3に変換する (ffmpegがあれば).

    WAVは1分あたり約10MBあり、生成を繰り返すとディスクを使い切る。
    既定でMP3に変換してWAVを消す。
    """
    if shutil.which("ffmpeg") is None:
        return None
    mp3 = os.path.splitext(wav_path)[0] + ".mp3"
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav_path,
                        "-codec:a", "libmp3lame", "-b:a", "192k", mp3],
                       capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(mp3):
        return None
    if not keep_wav:
        os.remove(wav_path)
    return mp3


def render(midi_path: str, wav_path: str, engine: str = "auto",
           soundfont: str | None = None, timbre: str = "piano",
           sr: int = 44100, reverb: float = 0.25, stereo: bool = True,
           mp3: bool = True, keep_wav: bool = False) -> tuple[str, str]:
    """
    MIDIを音声にする. 戻り値: (出力パス, 使ったエンジン名)

    mp3=True (既定) なら ffmpeg でMP3に変換し、WAVは消す。
    WAVは1分10MBほどあり、繰り返し生成するとディスクを圧迫するため。
    """
    eng, sf = choose_engine(engine, soundfont)
    if eng == "fluidsynth":
        render_with_fluidsynth(midi_path, wav_path, sf, sr=sr,
                               reverb=reverb > 0)
        name = f"fluidsynth ({os.path.basename(sf)})"
    else:
        from src.synth import midi_file_to_wav
        midi_file_to_wav(midi_path, wav_path, timbre=timbre, sr=sr,
                         reverb=reverb, stereo=stereo)
        name = f"builtin ({timbre})"

    if mp3:
        out = to_mp3(wav_path, keep_wav=keep_wav)
        if out:
            return out, name
    return wav_path, name
