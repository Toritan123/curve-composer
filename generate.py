"""
学習済みモデルで作曲し、MIDI と WAV を書き出す.

基本:
    ./.venv/bin/python generate.py

調と構成を指定する:
    ./.venv/bin/python generate.py --key A --minor --curve arch --bars 32

盛り上がりを自分で描く (小節をまたぐ緊張度を数値で指定):
    ./.venv/bin/python generate.py --curve 0.1,0.3,1.0,0.4

主題を反復させて曲らしくする:
    ./.venv/bin/python generate.py --structure 0.8 --structure_period 4
"""
import argparse
import os

import numpy as np
import torch

from src.model import GPT, GPTConfig
from src.steering import (MusicSteerer, describe_key, make_curve, CURVE_SHAPES,
                          tension_to_density, tension_to_register)
from src.render_engine import render as render_audio
from src.synth import TIMBRES
from src.tokenizer import (
    BAR_ID, BOS, DENS_IDS, EOS, KEY_IDS, MODE_IDS, N_DENSITY, N_REGISTER,
    PITCH_ID_MAX, PITCH_ID_MIN, REG_IDS, decode_tokens, tokens_to_notes_summary,
)

CKPT = "checkpoints/model.pt"
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def get_device(choice: str = "auto") -> str:
    """
    生成に使うデバイスを決める.

    1トークンずつ生成する処理は計算量が小さく、MacのMPSでは
    毎ステップのGPU同期の方が重くなりCPUより遅くなることが多い。
    そのため auto では CUDA があれば使い、なければ CPU を選ぶ。
    (MPSを試したいときは --device mps)
    """
    if choice != "auto":
        return choice
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_key(s: str) -> int:
    s = s.strip().capitalize().replace("Db", "C#").replace("Eb", "D#")
    s = s.replace("Gb", "F#").replace("Ab", "G#").replace("Bb", "A#")
    if s not in NOTE_NAMES:
        raise SystemExit(f"[!] 調 '{s}' が不正です。{NOTE_NAMES} から選んでください。")
    return NOTE_NAMES.index(s)


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--n", type=int, default=3, help="生成する曲数")
    ap.add_argument("--bars", type=int, default=32, help="長さ(小節数)")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--out", default="output", help="出力フォルダ")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "mps", "cuda"],
                    help="生成に使うデバイス (既定autoはCPU優先: 逐次生成では速い)")

    g = ap.add_argument_group("音楽の指定")
    g.add_argument("--key", default=None, help="調 (C, F#, A など). 省略でランダム")
    g.add_argument("--minor", action="store_true", help="短調にする")
    g.add_argument("--curve", default="song",
                   help=f"盛り上がりの形: {list(CURVE_SHAPES)} または 0.2,0.8,0.4")
    g.add_argument("--scale", type=float, default=0.85,
                   help="調性の厳しさ 0=自由 1=スケール外を完全禁止")
    g.add_argument("--dynamics", type=float, default=1.0,
                   help="カーブに合わせて音数と強弱を動かす強さ 0=なし")
    g.add_argument("--structure", type=float, default=0.6,
                   help="主題を反復させる強さ 0=なし")
    g.add_argument("--structure_period", type=int, default=4,
                   help="何小節前を参照して反復させるか")
    g.add_argument("--density", type=int, default=None,
                   help=f"音の密度を固定 0-{N_DENSITY-1} (既定はカーブに従う)")
    g.add_argument("--register", type=int, default=None,
                   help=f"音域を固定 0-{N_REGISTER-1} (既定はカーブに従う)")

    s = ap.add_argument_group("サンプリング")
    s.add_argument("--temperature", type=float, default=0.95)
    s.add_argument("--top_k", type=int, default=40)
    s.add_argument("--top_p", type=float, default=0.95)

    a = ap.add_argument_group("音声化")
    a.add_argument("--bpm", type=float, default=110.0)
    a.add_argument("--engine", default="auto",
                   choices=["auto", "fluidsynth", "builtin"],
                   help="音源. autoはfluidsynth+サウンドフォントがあれば使う")
    a.add_argument("--soundfont", default=None, help=".sf2/.sf3 のパス")
    a.add_argument("--timbre", default="piano", choices=sorted(TIMBRES),
                   help="音色 (builtinエンジンのときだけ有効)")
    a.add_argument("--reverb", type=float, default=0.25)
    a.add_argument("--keep-wav", action="store_true",
                   help="MP3に変換した後もWAVを残す (既定は消す)")
    a.add_argument("--no_wav", action="store_true", help="WAVを作らない")

    args = ap.parse_args()

    if not os.path.exists(args.ckpt):
        raise SystemExit(f"[!] {args.ckpt} がありません。先に train.py を実行してください。")

    device = get_device(args.device)
    ck = torch.load(args.ckpt, map_location=device)
    model = GPT(GPTConfig(**ck["cfg"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    vl = ck.get("val_loss")
    print(f"モデル読込: {args.ckpt} "
          f"({ck.get('iter','?')}反復" + (f", val {vl:.4f}" if vl else "") + ")")

    os.makedirs(args.out, exist_ok=True)
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    curve = make_curve(args.curve, args.bars)
    rng = np.random.default_rng(args.seed)

    for i in range(args.n):
        key = parse_key(args.key) if args.key else int(rng.integers(0, 12))
        is_min = args.minor

        steerer = MusicSteerer(
            key=key, is_minor=is_min, scale_strength=args.scale,
            tension=curve, total_bars=args.bars,
            density=args.density, register=args.register,
            vel_strength=args.dynamics, density_strength=args.dynamics,
            structure_strength=args.structure,
            structure_period=args.structure_period,
            device=device)

        # プロンプト: 開始 + 制御トークン (最初の緊張度に対応する値)
        t0 = float(curve[0])
        d0 = args.density if args.density is not None else tension_to_density(t0)
        r0 = args.register if args.register is not None else tension_to_register(t0)
        prompt = [BOS, KEY_IDS[key], MODE_IDS[1 if is_min else 0],
                  DENS_IDS[int(np.clip(d0, 0, N_DENSITY - 1))],
                  REG_IDS[int(np.clip(r0, 0, N_REGISTER - 1))]]
        idx = torch.tensor([prompt], dtype=torch.long, device=device)

        # 指定した小節数に達したら止める
        state = {"bars": 0}

        def on_token(tok, step, _s=state):
            # 指定の小節数を書き終えたら、そこで生成を止める
            if tok == BAR_ID:
                _s["bars"] += 1
                return _s["bars"] > args.bars
            return False

        # 上限は多めに取る (密度が高いと1小節あたりのトークン数が増えるため)。
        # 実際には上の on_token が小節数に達した時点で打ち切る。
        budget = int(args.bars * 220) + 400
        out = model.generate(
            idx, max_new_tokens=budget, temperature=args.temperature,
            top_k=args.top_k, top_p=args.top_p, eos_id=EOS,
            logit_fn=steerer, callback=on_token)

        ids = out[0].tolist()
        # 指定小節数で切り詰める。ただし切った結果が無音になるなら
        # 音が出るところまで伸ばす (静かな出だしを求めた場合の保険)。
        bar_at = [j for j, t in enumerate(ids) if t == BAR_ID]
        if len(bar_at) > args.bars:
            cut = bar_at[args.bars]
            while (cut < len(ids)
                   and not any(PITCH_ID_MIN <= t <= PITCH_ID_MAX
                               for t in ids[:cut])):
                nxt = [b for b in bar_at if b > cut]
                if not nxt:
                    cut = len(ids)
                    break
                cut = nxt[0]
            ids = ids[:cut]

        base = os.path.join(args.out, f"gen_{i+1:02d}")
        mid = decode_tokens(ids, base + ".mid", bpm=args.bpm)
        if mid is None:
            print(f"[!] {i+1}曲目: 音が生成されませんでした")
            continue
        n_notes, n_bars = tokens_to_notes_summary(ids)
        line = (f"[✓] {base}.mid  {describe_key(key, is_min)}  "
                f"{n_bars}小節 {n_notes}音  カーブ={args.curve}")
        if not args.no_wav:
            _p, eng = render_audio(mid, base + ".wav", engine=args.engine,
                                  soundfont=args.soundfont,
                                  timbre=args.timbre, reverb=args.reverb,
                                  keep_wav=args.keep_wav)
            line += f"  -> {os.path.basename(_p)} [{eng}]"
        print(line)

    print(f"\n出力先: {args.out}/")


if __name__ == "__main__":
    main()
