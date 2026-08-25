"""
data/midi/ 以下のMIDIを全てトークン化し、学習用データを作る.

使い方:
    ./.venv/bin/python prepare_data.py
    ./.venv/bin/python prepare_data.py --dir data/midi/pop909 --workers 8

出力:
    data/train.npy / data/val.npy   … トークンID列 (曲単位で分割)
    data/meta.json                  … 語彙サイズなどの情報

学習/検証は「曲単位」で分ける。同じ曲の前半と後半が両方に入ると
検証の意味がなくなる (データ漏洩) ため。
"""
import argparse
import glob
import json
import os
import random
from multiprocessing import Pool

import numpy as np

from src.tokenizer import VOCAB_SIZE, encode_midi, CHUNK_BARS, BAR_STEPS


def _encode_one(path):
    try:
        return path, encode_midi(path)
    except Exception:
        return path, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/midi", help="MIDIを探すフォルダ")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    paths = []
    for ext in ("*.mid", "*.midi", "*.MID"):
        paths += glob.glob(os.path.join(args.dir, "**", ext), recursive=True)
    paths = sorted(set(paths))
    if not paths:
        print(f"[!] {args.dir}/ にMIDIがありません。")
        return

    print(f"{len(paths)} 個のMIDIを {args.workers} プロセスで変換します…")
    with Pool(args.workers) as pool:
        results = pool.map(_encode_one, paths, chunksize=8)

    songs = [ids for _, ids in results if len(ids) > 32]
    skipped = len(results) - len(songs)
    if not songs:
        print("[!] 有効な曲がありませんでした。")
        return

    # 曲単位でシャッフルして分割
    random.Random(args.seed).shuffle(songs)
    n_val = max(1, int(len(songs) * args.val_frac))
    val_songs, train_songs = songs[:n_val], songs[n_val:]

    train = np.concatenate([np.asarray(s, dtype=np.int16) for s in train_songs])
    val = np.concatenate([np.asarray(s, dtype=np.int16) for s in val_songs])

    os.makedirs("data", exist_ok=True)
    np.save("data/train.npy", train)
    np.save("data/val.npy", val)
    meta = {
        "vocab_size": VOCAB_SIZE,
        "n_songs": len(songs),
        "n_train_songs": len(train_songs),
        "n_val_songs": len(val_songs),
        "train_tokens": int(train.size),
        "val_tokens": int(val.size),
        "chunk_bars": CHUNK_BARS,
        "bar_steps": BAR_STEPS,
        "source_dir": args.dir,
    }
    with open("data/meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    lens = [len(s) for s in songs]
    print(f"\n[✓] {len(songs)} 曲を変換 (スキップ {skipped} 曲)")
    print(f"    学習 {train.size:,} トークン / 検証 {val.size:,} トークン")
    print(f"    1曲あたり平均 {int(np.mean(lens)):,} トークン "
          f"(最短 {min(lens):,} / 最長 {max(lens):,})")
    print(f"    語彙サイズ {VOCAB_SIZE}")


if __name__ == "__main__":
    main()
