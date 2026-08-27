"""
MIDI を WAV に変換する (サウンドフォント不要).

    ./.venv/bin/python render.py output/gen_01.mid
    ./.venv/bin/python render.py output/*.mid --timbre strings --reverb 0.4
    ./.venv/bin/python render.py song.mid -o song.wav --timbre epiano
"""
import argparse
import os
import time

from src.render_engine import render as render_audio
from src.synth import DEFAULT_TIMBRE, TIMBRES


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("midi", nargs="+", help="変換するMIDIファイル")
    ap.add_argument("-o", "--out", default=None,
                    help="出力先 (1ファイルのときのみ. 省略で同名の.wav)")
    ap.add_argument("--engine", default="auto",
                    choices=["auto", "fluidsynth", "builtin"],
                    help="音源. autoはfluidsynth+サウンドフォントがあれば使う")
    ap.add_argument("--soundfont", default=None, help=".sf2/.sf3 のパス")
    ap.add_argument("--timbre", default=DEFAULT_TIMBRE, choices=sorted(TIMBRES),
                    help="音色 (builtinエンジンのときだけ有効)")
    ap.add_argument("--reverb", type=float, default=0.25, help="残響 0-1")
    ap.add_argument("--mono", action="store_true", help="モノラルで出力")
    ap.add_argument("--sr", type=int, default=44100, help="サンプリングレート")
    args = ap.parse_args()

    if args.out and len(args.midi) > 1:
        raise SystemExit("[!] -o は1ファイルのときだけ使えます。")

    for path in args.midi:
        if not os.path.exists(path):
            print(f"[!] 見つかりません: {path}")
            continue
        out = args.out or os.path.splitext(path)[0] + ".wav"
        t = time.time()
        try:
            # 戻り値のパスを使う。MP3に変換した場合はWAVが消えているので、
            # 頼んだパスを見に行くと存在しない。
            out, eng = render_audio(path, out, engine=args.engine,
                                    soundfont=args.soundfont,
                                    timbre=args.timbre, sr=args.sr,
                                    reverb=args.reverb, stereo=not args.mono)
        except Exception as e:
            print(f"[!] {path}: 変換に失敗しました ({e})")
            continue
        mb = os.path.getsize(out) / 1e6
        print(f"[✓] {path} -> {out}  ({mb:.1f}MB, {time.time()-t:.1f}秒, {eng})")


if __name__ == "__main__":
    main()
