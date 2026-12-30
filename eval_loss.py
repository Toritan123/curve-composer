"""
検証lossと次トークン的中率を測る (どの保存データでも同じ条件で比べられる).

    ./.venv/bin/python eval_loss.py --ckpt checkpoints/model_gm_v3.pt \
        --data data/holdout_v3.npy

区間の位置は seed だけで決まるので、モデル同士を同じ場所で比べられる。
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from src.model import GPT, GPTConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=600, help="測る区間の数")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    dev = args.device or ("mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")
    for ckpt in args.ckpt:
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        model = GPT(GPTConfig(**c["cfg"]))
        model.load_state_dict(c["model"])
        model.to(dev).eval()
        size = c["cfg"]["block_size"]
        for path in args.data:
            data = np.load(path, mmap_mode="r")
            at = np.random.default_rng(0).integers(
                0, len(data) - size - 1, size=args.n)
            loss, acc = [], []
            for i in range(0, args.n, args.batch):
                w = np.stack([data[s:s + size + 1] for s in at[i:i + args.batch]])
                w = w.astype(np.int64)
                x = torch.from_numpy(np.ascontiguousarray(w[:, :-1])).to(dev)
                y = torch.from_numpy(np.ascontiguousarray(w[:, 1:])).to(dev)
                with torch.no_grad():
                    logits, _ = model(x, y)
                    ce = F.cross_entropy(logits.float().transpose(1, 2), y,
                                         reduction="none")
                loss += ce.mean(1).tolist()
                acc += (logits.argmax(-1) == y).float().mean(1).tolist()
            loss = np.array(loss)
            print(f"{ckpt}  {path}  loss {loss.mean():.4f} "
                  f"±{loss.std() / len(loss) ** .5:.4f}  "
                  f"的中率 {np.mean(acc):.1%}  ({len(loss)}区間)", flush=True)


if __name__ == "__main__":
    main()
