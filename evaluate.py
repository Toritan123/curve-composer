"""
ステアリングの効果を客観的な数値で測る.

    ./.venv/bin/python evaluate.py
    ./.venv/bin/python evaluate.py --n 8 --bars 32

各設定で複数曲を生成し、以下を測る:

  調外率            指定した調のスケールから外れた音の割合 (低いほど調性が明確)
  音高エントロピー   音使いの多様性 (低すぎると単調、高すぎると無秩序)
  自己相似度        4小節前と同じ拍で同じ音が鳴る割合 (高いほど反復構造がある)
  密度相関          「盛り上がりカーブ」と実際の音数の相関 (1に近いほど指示に従う)
  強さ相関          カーブと実際のベロシティの相関
"""
import argparse
import os

import numpy as np
import torch

from src.model import GPT, GPTConfig
from src.steering import (MusicSteerer, make_curve, tension_to_density,
                          tension_to_register)
from src.tokenizer import (
    BAR_ID, BOS, DENS_IDS, EOS, ID2TOK, KEY_IDS, MODE_IDS, N_DENSITY,
    N_REGISTER, N_VEL_BINS, REG_IDS, scale_pitch_classes,
)


def get_device(choice: str = "auto") -> str:
    """逐次生成はCPUの方が速いことが多いので auto では CPU を選ぶ."""
    if choice != "auto":
        return choice
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_events(ids):
    """トークン列を (小節, 拍位置, 音高, 強さ) のリストに変換する."""
    ev, bar, pos = [], -1, 0
    pending = None
    for t in ids:
        s = ID2TOK.get(int(t), "")
        if s == "BAR":
            bar += 1; pos = 0
        elif s.startswith("POS_"):
            pos = int(s[4:])
        elif s.startswith("PITCH_"):
            pending = int(s[6:])
        elif s.startswith("VEL_") and pending is not None:
            ev.append((max(0, bar), pos, pending, int(s[4:])))
            pending = None
    return ev


def metrics(ev, key, is_minor, curve, n_bars, period=4):
    """生成結果から各指標を計算する."""
    if len(ev) < 8:
        return None
    pcs = scale_pitch_classes(key, is_minor)
    pitches = np.array([e[2] for e in ev])
    bars = np.array([e[0] for e in ev])
    vels = np.array([e[3] for e in ev])

    out_ratio = float(np.mean([(p % 12) not in pcs for p in pitches]))

    hist = np.bincount(pitches % 12, minlength=12).astype(float)
    hist /= hist.sum()
    ent = float(-np.sum(hist[hist > 0] * np.log2(hist[hist > 0])))

    # 自己相似度: period小節前の同じ拍に同じ音高クラスがあるか
    table = {}
    for b, p, pit, _ in ev:
        table.setdefault((b, p), set()).add(pit % 12)
    hit = tot = 0
    for (b, p), s in table.items():
        prev = table.get((b - period, p))
        if prev:
            tot += 1
            hit += 1 if (s & prev) else 0
    selfsim = hit / tot if tot else 0.0

    # カーブへの追従度
    nb = max(int(bars.max()) + 1, 2)
    dens = np.bincount(bars, minlength=nb).astype(float)
    vel_per_bar = np.array([vels[bars == b].mean() if np.any(bars == b) else np.nan
                            for b in range(nb)])
    tgt = np.interp(np.linspace(0, 1, nb), np.linspace(0, 1, len(curve)), curve)

    def corr(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 3 or np.std(a[m]) < 1e-9 or np.std(b[m]) < 1e-9:
            return float("nan")
        return float(np.corrcoef(a[m], b[m])[0, 1])

    return {
        "調外率": out_ratio,
        "音高エントロピー": ent,
        "自己相似度": selfsim,
        "密度相関": corr(dens, tgt),
        "強さ相関": corr(vel_per_bar, tgt),
        "音数": len(ev),
        "小節数": nb,
    }


def run_setting(model, device, name, n, bars, curve_name, scale, structure,
                key, is_minor, temperature, top_k, seed, dynamics=1.0):
    curve = make_curve(curve_name, bars)
    rows = []
    for i in range(n):
        torch.manual_seed(seed + i)
        st = MusicSteerer(key=key, is_minor=is_minor, scale_strength=scale,
                          tension=curve, total_bars=bars,
                          vel_strength=dynamics, density_strength=dynamics,
                          structure_strength=structure, structure_period=4,
                          device=device)
        t0 = float(curve[0])
        prompt = [BOS, KEY_IDS[key], MODE_IDS[1 if is_minor else 0],
                  DENS_IDS[tension_to_density(t0)],
                  REG_IDS[tension_to_register(t0)]]
        idx = torch.tensor([prompt], dtype=torch.long, device=device)
        seen = {"bars": 0}

        def stop(tok, step, _s=seen):
            if tok == BAR_ID:
                _s["bars"] += 1
                return _s["bars"] > bars
            return False

        out = model.generate(idx, max_new_tokens=bars * 220 + 400,
                             temperature=temperature, top_k=top_k,
                             eos_id=EOS, logit_fn=st, callback=stop)
        ids = out[0].tolist()
        m = metrics(parse_events(ids), key, is_minor, curve, bars)
        if m:
            rows.append(m)
    if not rows:
        return None
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/model.pt")
    ap.add_argument("--n", type=int, default=6, help="各設定あたりの生成数")
    ap.add_argument("--bars", type=int, default=32)
    ap.add_argument("--key", type=int, default=0)
    ap.add_argument("--minor", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "mps", "cuda"])
    args = ap.parse_args()

    if not os.path.exists(args.ckpt):
        raise SystemExit(f"[!] {args.ckpt} がありません。")
    device = get_device(args.device)
    ck = torch.load(args.ckpt, map_location=device)
    model = GPT(GPTConfig(**ck["cfg"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"モデル: {args.ckpt} ({ck.get('iter','?')}反復)  device={device}")
    print(f"各設定 {args.n} 曲 × {args.bars} 小節 で評価します\n")

    settings = [
        ("素の生成 (制御なし)",
         dict(curve_name="arch", scale=0.0, structure=0.0, dynamics=0.0)),
        ("+ 調性制約",
         dict(curve_name="arch", scale=1.0, structure=0.0, dynamics=0.0)),
        ("+ 緊張度カーブ",
         dict(curve_name="arch", scale=1.0, structure=0.0, dynamics=1.0)),
        ("+ 構造バイアス (全部入り)",
         dict(curve_name="arch", scale=1.0, structure=0.8, dynamics=1.0)),
    ]

    results = []
    for name, kw in settings:
        r = run_setting(model, device, name, args.n, args.bars,
                        key=args.key, is_minor=args.minor,
                        temperature=args.temperature, top_k=args.top_k,
                        seed=args.seed, **kw)
        results.append((name, r))
        print(f"  {name} … 完了")

    cols = ["調外率", "自己相似度", "密度相関", "強さ相関", "音高エントロピー", "音数"]
    w = max(len(n) for n, _ in results) + 2
    print("\n" + "=" * (w + 62))
    print(f"{'設定':<{w}}" + "".join(f"{c:>12}" for c in cols))
    print("-" * (w + 62))
    for name, r in results:
        if r is None:
            print(f"{name:<{w}}  (生成失敗)")
            continue
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:>12.0f}" if c == "音数" else f"{v:>12.3f}")
        print(f"{name:<{w}}" + "".join(cells))
    print("=" * (w + 62))
    print("調外率↓ 自己相似度↑ 密度相関↑ 強さ相関↑ が効いている証拠")


if __name__ == "__main__":
    main()
