"""
既存曲のパートだけを書き直す.

    python infill.py song.mid --track bass            # ベースを書き直す
    python infill.py song.mid --track drums --n 3     # ドラムの案を3つ
    python infill.py song.mid --track bass --to 34    # 別の音色に差し替え
    python infill.py song.mid --add strings           # 無いパートを足す

他のパートはそのまま残ります。出力は全パート入りのMIDIなので、
差し替えた結果を曲の中で聴けます。
"""
import argparse
import os

import pretty_midi
import torch

from src.checkpoints import load_checkpoint
from src.infill import (
    drop_track, parse_song, replace_track, source_bpm,
)
from src.model import GPT, GPTConfig
from src.render_engine import render as render_audio
from src.steering_gm import parse_instruments
from src.synth import TIMBRES
from src.tokenizer import estimate_key
from src.tokenizer_gm import (
    DRUM_PROGRAM, GM_FAMILIES, PITCH_IDS, decode_tokens, encode_midi,
    program_name, summary,
)

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def one_instrument(spec: str) -> int:
    """
    1つのパートに解決する.

    ファミリー名 (strings など) は編成プリセットにも同じ名前があるので、
    ここでは先にファミリーとして読む (欲しいのは1パートなので)。
    """
    key = spec.strip().lower()
    if key in GM_FAMILIES:
        return list(GM_FAMILIES[key])[0]
    progs = parse_instruments(spec)
    if len(progs) != 1:
        raise SystemExit(
            f"[!] パートは1つだけ指定してください。'{spec}' は編成の名前です "
            f"({', '.join(program_name(p) for p in progs)})。"
            f"楽器名 ({', '.join(GM_FAMILIES)}) か program番号で指定してください")
    return progs[0]


def resolve_in_song(spec: str, present: list[int]) -> int:
    """
    曲の中にある実際のパートに解決する.

    "bass" のようなファミリー名は代表音色 (program 32) になるが、
    曲が使っているのは別の番号 (33 など) のことが多い。
    ファミリー指定のときは、曲に実在するパートから選ぶ。
    """
    key = spec.strip().lower()
    if key in GM_FAMILIES:
        hit = [p for p in present if p in GM_FAMILIES[key]]
        if len(hit) == 1:
            return hit[0]
        if not hit:
            raise SystemExit(
                f"[!] '{spec}' のパートは元曲にありません。"
                f"あるのは {', '.join(program_name(p) for p in present)} です")
        raise SystemExit(
            f"[!] '{spec}' が {len(hit)}パートに当てはまります "
            f"({', '.join(program_name(p) for p in hit)})。"
            f"program番号で指定してください")
    return one_instrument(spec)


def song_key(ids):
    """トークン列から調を推定する (ドラム以外の音高を使う)."""
    _, bars = parse_song(ids)
    pitches, durs = [], []
    for b in bars:
        for prog, body in b["tracks"].items():
            if prog >= DRUM_PROGRAM:
                continue
            for t in body:
                if PITCH_IDS[0] <= t <= PITCH_IDS[-1]:
                    pitches.append(t - PITCH_IDS[0])
                    durs.append(1)
    if not pitches:
        return 0, False
    return estimate_key(pitches, durs)


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter, epilog=__doc__)
    ap.add_argument("midi", help="元になるMIDIファイル")
    ap.add_argument("--track", default=None,
                    help="書き直すパート (bass, drums, 33 など)")
    ap.add_argument("--add", default=None,
                    help="元曲に無いパートを足す")
    ap.add_argument("--to", default=None,
                    help="--track と併用. 書き直したうえで別の音色にする")
    ap.add_argument("--n", type=int, default=1, help="出す案の数")
    ap.add_argument("--out", default="output/infill")
    ap.add_argument("--ckpt", default="checkpoints/model_gm.pt")
    ap.add_argument("--max_tracks", type=int, default=6)
    ap.add_argument("--every-bar", action="store_true",
                    help="元曲でそのパートが休んでいる小節にも置く")
    ap.add_argument("--scale", type=float, default=0.8,
                    help="調から外れる音の抑制 0-1")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=100)
    ap.add_argument("--top_p", type=float, default=0.97)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "mps", "cuda"])
    ap.add_argument("--bpm", type=float, default=None,
                    help="省略すると元MIDIのテンポを使う")
    ap.add_argument("--engine", default="auto",
                    choices=["auto", "fluidsynth", "builtin"])
    ap.add_argument("--soundfont", default=None)
    ap.add_argument("--timbre", default="piano", choices=sorted(TIMBRES))
    ap.add_argument("--no_wav", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(args.midi):
        raise SystemExit(f"[!] {args.midi} がありません")
    if bool(args.track) == bool(args.add):
        raise SystemExit("[!] --track か --add のどちらか一方を指定してください")
    if args.to and not args.track:
        raise SystemExit("[!] --to は --track と一緒に使います")

    # 生成は1トークンずつなので、MPSは同期の方が高くつく (generate_gm.py と同じ)
    device = ("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else args.device

    ids = encode_midi(args.midi, max_tracks=args.max_tracks)
    if not ids:
        raise SystemExit(f"[!] {args.midi} を読み取れませんでした")
    n0, b0, progs0 = summary(ids)
    print(f"元曲: {os.path.basename(args.midi)}  {b0}小節 {n0}音")
    print(f"      {', '.join(program_name(p) for p in progs0)}")

    old = resolve_in_song(args.track, progs0) if args.track else None
    target = (one_instrument(args.to) if args.to
              else old if old is not None else one_instrument(args.add))
    if args.add and target in progs0:
        raise SystemExit(
            f"[!] {program_name(target)} は既にあります。"
            f"書き直すなら --track を使ってください")

    if args.to and old != target:
        # 元の音色を消してから、新しい音色として書き直す
        ids = drop_track(ids, old)
        print(f"差し替え: {program_name(old)} -> {program_name(target)}")
    elif args.add:
        print(f"追加: {program_name(target)}")
    else:
        print(f"書き直し: {program_name(target)}")

    ck = load_checkpoint(args.ckpt, "gm", device)
    model = GPT(GPTConfig(**ck["cfg"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"モデル: {args.ckpt} ({ck.get('iter','?')}反復"
          + (f", val {ck['val_loss']:.4f}" if ck.get("val_loss") else "") + ")")

    key, is_minor = song_key(ids)
    print(f"推定した調: {NOTE_NAMES[key]}{'m' if is_minor else ''}")

    bpm = args.bpm
    if bpm is None:
        try:
            bpm = source_bpm(pretty_midi.PrettyMIDI(args.midi)) or 110.0
        except Exception:
            bpm = 110.0
    print(f"テンポ: {bpm:.1f} BPM")

    if args.seed is not None:
        torch.manual_seed(args.seed)

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.midi))[0]
    label = program_name(target).replace(":", "").replace(" ", "")

    for i in range(args.n):
        new_ids = replace_track(
            model, ids, target, key=key, is_minor=is_minor, device=device,
            temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            scale_strength=args.scale,
            every_bar=True if args.every_bar else None)
        if not new_ids:
            print(f"[!] {i+1}案目: 生成できませんでした")
            continue

        base = os.path.join(args.out, f"{stem}_{label}_{i+1:02d}")
        mid = decode_tokens(new_ids, base + ".mid", bpm=bpm)
        if mid is None:
            print(f"[!] {i+1}案目: 音になりませんでした")
            continue
        n, b, progs = summary(new_ids)
        line = f"[✓] {base}.mid  {b}小節 {n}音  {len(progs)}パート"
        if not args.no_wav:
            p, eng = render_audio(mid, base + ".wav", engine=args.engine,
                                  soundfont=args.soundfont, timbre=args.timbre)
            line += f"  -> {os.path.basename(p)} [{eng}]"
        print(line)

    print(f"\n出力先: {args.out}/")


if __name__ == "__main__":
    main()
