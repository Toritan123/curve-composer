"""
GMマルチトラックで作曲する.

編成を指定して作らせる:
    python generate_gm.py --instruments band --key F --bars 32

パートごとに別の盛り上がり方をさせる:
    python generate_gm.py --instruments pianotrio \
        --curve arch --track-curve drums=flat --track-curve bass=build

Aメロ・サビのある1曲を作る:
    python generate_gm.py --form pop
    python generate_gm.py --form "I4 A8 C8 A8 C8 O4"

自分のMIDIの続きを書かせる:
    python generate_gm.py --continue-from mysong.mid --bars 16

使える編成: piano pianotrio band rock strings orchestra synth jazz
または "0,33,drums" のようにGM program番号で直接指定
"""
import argparse
import os

import numpy as np
import torch

from src.checkpoints import load_checkpoint
from src.form import FORMS, NAMES, SongBuilder, parse_form
from src.model import GPT, GPTConfig
from src.render_engine import render as render_audio
from src.steering import CURVE_SHAPES, make_curve, tension_to_density, tension_to_register
from src.steering_gm import ENSEMBLES, GMSteerer, parse_instruments
from src.synth import TIMBRES
from src.tokenizer_gm import (
    BAR_ID, BOS, DENS_IDS, DRUM_PROGRAM, EOS, KEY_IDS, MODE_IDS, PITCH_ID_MAX,
    PITCH_ID_MIN, REG_IDS, decode_tokens, encode_midi, program_name, summary,
)

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def parse_key(s):
    s = s.strip().capitalize()
    for a, b in (("Db","C#"),("Eb","D#"),("Gb","F#"),("Ab","G#"),("Bb","A#")):
        s = s.replace(a, b)
    if s not in NOTE_NAMES:
        raise SystemExit(f"[!] 調 '{s}' が不正です")
    return NOTE_NAMES.index(s)


def write_free(model, args, key, palette, curve, track_curves, seed_ids, device):
    """構成を決めずに、カーブだけを与えて書かせる."""
    st = GMSteerer(key=key, is_minor=args.minor, instruments=palette,
                   total_bars=args.bars, curve=curve,
                   track_curves=track_curves,
                   scale_strength=args.scale, dynamics=args.dynamics,
                   structure_strength=args.structure,
                   structure_period=args.structure_period,
                   ensemble_period=args.ensemble_period,
                   device=device)

    if seed_ids is not None:
        prompt = list(seed_ids)
    else:
        t0 = float(curve[0])
        prompt = [BOS, KEY_IDS[key], MODE_IDS[1 if args.minor else 0],
                  DENS_IDS[tension_to_density(t0)],
                  REG_IDS[tension_to_register(t0)]]
    idx = torch.tensor([prompt], dtype=torch.long, device=device)

    state = {"bars": 0}

    def stop(tok, step, _s=state):
        if tok == BAR_ID:
            _s["bars"] += 1
            return _s["bars"] > args.bars
        return False

    out = model.generate(idx, max_new_tokens=args.bars * 320 + 600,
                         temperature=args.temperature, top_k=args.top_k,
                         top_p=args.top_p, eos_id=EOS,
                         logit_fn=st, callback=stop)
    ids = out[0].tolist()
    if seed_ids is not None:
        ids = ids[len(prompt):]      # 手がかり部分は出力しない
    return ids


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=__doc__)
    ap.add_argument("--n", type=int, default=2, help="生成する曲数")
    ap.add_argument("--bars", type=int, default=32)
    ap.add_argument("--ckpt", default="checkpoints/model_gm.pt")
    ap.add_argument("--out", default="output")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "mps", "cuda"])

    g = ap.add_argument_group("音楽の指定")
    g.add_argument("--instruments", default="band",
                   help=f"編成. {list(ENSEMBLES)} または '0,33,drums'")
    g.add_argument("--key", default=None, help="調 (C, F# など). 省略でランダム")
    g.add_argument("--minor", action="store_true")
    g.add_argument("--form", default=None,
                   help=f"曲の構成. {list(FORMS)} または 'I4 A8 B8 C8'. 同じ文字の"
                        "区間は同じ内容が戻る. 長さと盛り上がりも構成で決まるので "
                        "--bars と --curve は使わない")
    g.add_argument("--curve", default="song",
                   help=f"全体の盛り上がり: {list(CURVE_SHAPES)} または 0.2,0.9")
    g.add_argument("--track-curve", action="append", default=[],
                   metavar="INST=CURVE",
                   help="パート別カーブ. 例 drums=flat bass=build (複数可)")
    g.add_argument("--scale", type=float, default=0.8,
                   help="調性の厳しさ 0=自由 1=スケール外を完全禁止")
    g.add_argument("--dynamics", type=float, default=1.0)
    g.add_argument("--structure", type=float, default=0.6)
    g.add_argument("--structure_period", type=int, default=4)
    g.add_argument("--ensemble_period", type=int, default=8, metavar="BARS",
                   help="宣言した楽器を最低1回鳴らす間隔 (小節). 0で保証を切る")

    c = ap.add_argument_group("続きの生成")
    c.add_argument("--continue-from", default=None, metavar="MIDI",
                   help="このMIDIの続きを書かせる")
    c.add_argument("--context-bars", type=int, default=8,
                   help="元MIDIの末尾から何小節を手がかりにするか")

    s = ap.add_argument_group("サンプリング")
    # GMは語彙が広く、控えめなサンプリングだと同じ数音を繰り返してしまう。
    # 温度1.1/top_k100で、1パートの音種が学習データ(中央値13)並みになる。
    # v4で測って決めた値。1.1ではドラムが小節ごとに変わりすぎた
    # (隣の小節との一致: 1.1で0.56, 0.9で0.84, 実曲0.74)。v3以前は1.1で調整していた。
    s.add_argument("--temperature", type=float, default=0.9,
                   help="ランダムさ. 低いほどリズムが安定し、高いほど変化が増える "
                        "(v3以前のモデルは1.1で調整)")
    s.add_argument("--top_k", type=int, default=100)
    s.add_argument("--top_p", type=float, default=0.97)

    a = ap.add_argument_group("音声化")
    a.add_argument("--bpm", type=float, default=110.0)
    a.add_argument("--engine", default="auto",
                   choices=["auto", "fluidsynth", "builtin"])
    a.add_argument("--soundfont", default=None)
    a.add_argument("--timbre", default="piano", choices=sorted(TIMBRES))
    a.add_argument("--keep-wav", action="store_true",
                   help="MP3に変換した後もWAVを残す (既定は消す)")
    a.add_argument("--no_wav", action="store_true")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else args.device
    ck = load_checkpoint(args.ckpt, "gm", device)
    model = GPT(GPTConfig(**ck["cfg"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"モデル: {args.ckpt} ({ck.get('iter','?')}反復"
          + (f", val {ck['val_loss']:.4f}" if ck.get("val_loss") else "") + ")")

    # 続きを書かせるときは、指定がなければ元曲の楽器をそのまま使う。
    # 元曲に無い楽器で編成を固定すると、手がかりに出てくる楽器が
    # 禁止された状態になり、モデルが小節を閉じられなくなる。
    palette = None
    if args.continue_from and args.instruments == ap.get_default("instruments"):
        palette = None      # 後で元MIDIから決める
    else:
        palette = parse_instruments(args.instruments)
        print(f"編成: {', '.join(program_name(p) for p in palette)}")

    form = None
    if args.form:
        if args.continue_from:
            raise SystemExit("[!] --form と --continue-from は同時に使えません")
        try:
            form = parse_form(args.form)
        except ValueError as e:
            raise SystemExit(f"[!] {e}") from e

    curve = make_curve(args.curve, args.bars)
    track_curves = {}
    for spec in args.track_curve:
        if "=" not in spec:
            raise SystemExit(f"[!] --track-curve は INST=CURVE の形です: {spec}")
        who, shape = spec.split("=", 1)
        for p in parse_instruments(who):
            track_curves[p] = make_curve(shape, args.bars)
    if track_curves:
        print("パート別カーブ: " + ", ".join(
            f"{program_name(p)}={s.split('=',1)[1]}"
            for p, s in zip(track_curves, args.track_curve)))

    # 続きの生成: 元MIDIの末尾を手がかりにする
    seed_ids = None
    if args.continue_from:
        if not os.path.exists(args.continue_from):
            raise SystemExit(f"[!] {args.continue_from} がありません")
        src = encode_midi(args.continue_from, max_tracks=len(palette) if palette else 5)
        if not src:
            raise SystemExit(f"[!] {args.continue_from} を読み取れませんでした")
        bars_at = [i for i, t in enumerate(src) if t == BAR_ID]
        if len(bars_at) > args.context_bars:
            seed_ids = src[bars_at[-args.context_bars - 1]:]
        else:
            seed_ids = src[bars_at[0]:] if bars_at else src
        seed_ids = [t for t in seed_ids if t != EOS]
        n0, b0, pr = summary(seed_ids)
        print(f"手がかり: {os.path.basename(args.continue_from)} の末尾 "
              f"{b0}小節 {n0}音 ({', '.join(program_name(p) for p in pr)})")
        if palette is None:
            palette = pr or [0]
            print(f"編成: 元曲から引き継ぎ "
                  f"({', '.join(program_name(p) for p in palette)})")

    os.makedirs(args.out, exist_ok=True)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    for i in range(args.n):
        key = parse_key(args.key) if args.key else int(rng.integers(0, 12))
        plan = None
        if form:
            song = SongBuilder(
                model, palette, key=key, is_minor=args.minor, device=device,
                sampling=dict(temperature=args.temperature, top_k=args.top_k,
                              top_p=args.top_p),
                steer=dict(scale_strength=args.scale, dynamics=args.dynamics,
                           structure_strength=args.structure,
                           structure_period=args.structure_period,
                           ensemble_period=args.ensemble_period))
            ids, plan = song.build(form)
        else:
            ids = write_free(model, args, key, palette, curve, track_curves,
                             seed_ids, device)

        base = os.path.join(args.out, f"gm_{i+1:02d}")
        mid = decode_tokens(ids, base + ".mid", bpm=args.bpm)
        if mid is None:
            print(f"[!] {i+1}曲目: 音が生成されませんでした")
            continue
        n, b, progs = summary(ids)
        line = (f"[✓] {base}.mid  {NOTE_NAMES[key]}{'m' if args.minor else ''}  "
                f"{b}小節 {n}音  {len(progs)}パート")
        if not args.no_wav:
            _p, eng = render_audio(mid, base + ".wav", engine=args.engine,
                                  soundfont=args.soundfont, timbre=args.timbre,
                                  keep_wav=args.keep_wav)
            line += f"  -> {os.path.basename(_p)} [{eng}]"
        print(line)
        for x in plan or []:
            sec = x["start"] * 240 / args.bpm
            print(f"     {int(sec // 60)}:{int(sec % 60):02d}  "
                  f"{NAMES.get(x['label'], x['label'])} {x['bars']}小節"
                  + ("  (再登場)" if x["returned"] else ""))
        print(f"     使われた楽器: {', '.join(program_name(p) for p in progs)}")

    print(f"\n出力先: {args.out}/")


if __name__ == "__main__":
    main()
