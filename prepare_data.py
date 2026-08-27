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
import time
from multiprocessing import Pool

import numpy as np

from src.tokenizer import BAR_STEPS

_MODE = "piano"
_MAX_TRACKS = 5


def _encode_one(path):
    """
    1ファイルをトークン化する (プロセスプールから呼ばれる).

    親プロセスに渡す前に int16 の配列にしておく。Pythonのリストのまま
    返すと1トークンあたり8バイトのポインタを持つことになり、
    4万曲では数GBになってメモリが足りなくなる。
    """
    try:
        if _MODE == "gm":
            from src.tokenizer_gm import encode_midi as enc
            ids = enc(path, max_tracks=_MAX_TRACKS)
        else:
            from src.tokenizer import encode_midi as enc
            ids = enc(path)
    except Exception:
        ids = []
    return np.asarray(ids, dtype=np.int16)


def _init_worker(mode, max_tracks):
    global _MODE, _MAX_TRACKS
    _MODE, _MAX_TRACKS = mode, max_tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/midi", help="MIDIを探すフォルダ")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--mode", default="piano", choices=["piano", "gm"],
                    help="piano=全パートを1本に統合 / gm=GMマルチトラック")
    ap.add_argument("--max_tracks", type=int, default=5,
                    help="gmモードで残す最大パート数")
    ap.add_argument("--limit", type=int, default=0,
                    help="使う曲数の上限 (0=全部). 大きすぎるコーパス向け")
    args = ap.parse_args()

    paths = []
    for ext in ("*.mid", "*.midi", "*.MID"):
        paths += glob.glob(os.path.join(args.dir, "**", ext), recursive=True)
    paths = sorted(set(paths))
    if not paths:
        print(f"[!] {args.dir}/ にMIDIがありません。")
        return

    if args.limit and len(paths) > args.limit:
        random.Random(args.seed).shuffle(paths)
        paths = sorted(paths[:args.limit])

    if args.mode == "gm":
        from src.tokenizer_gm import VOCAB_SIZE as VS, CHUNK_BARS as CB
    else:
        from src.tokenizer import VOCAB_SIZE as VS, CHUNK_BARS as CB

    print(f"{len(paths)} 個のMIDIを {args.workers} プロセスで変換します "
          f"(mode={args.mode})…")
    songs, skipped, done, tokens = [], 0, 0, 0
    shortest, longest = 1 << 30, 0
    t0 = time.time()
    with Pool(args.workers, initializer=_init_worker,
              initargs=(args.mode, args.max_tracks)) as pool:
        # imap で1曲ずつ受け取る。map だと全曲ぶんを一度に抱えることになる。
        for ids in pool.imap_unordered(_encode_one, paths, chunksize=8):
            done += 1
            if ids.size > 32:
                songs.append(ids)
                tokens += ids.size
                shortest = min(shortest, int(ids.size))
                longest = max(longest, int(ids.size))
            else:
                skipped += 1
            if done % 2000 == 0 or done == len(paths):
                el = time.time() - t0
                eta = el / done * (len(paths) - done)
                print(f"  {done:6d}/{len(paths)}  {tokens/1e6:6.1f}Mトークン  "
                      f"経過{el/60:5.1f}分 残り{eta/60:5.1f}分", flush=True)
    if not songs:
        print("[!] 有効な曲がありませんでした。")
        return

    # 曲単位でシャッフルして分割
    random.Random(args.seed).shuffle(songs)
    n_val = max(1, int(len(songs) * args.val_frac))
    val_songs, train_songs = songs[:n_val], songs[n_val:]

    # 曲数は連結する前に控えておく (下で配列を捨てるため)
    n_songs, n_train, n_val_songs = len(songs), len(train_songs), len(val_songs)

    # concatenate は元の配列と結果の両方をメモリに置くので、
    # 連結し終えたぶんから元を捨てていく (8GB機で4万曲を通すため)。
    val = np.concatenate(val_songs)
    val_songs.clear()
    train = np.concatenate(train_songs)
    train_songs.clear()
    songs.clear()

    os.makedirs("data", exist_ok=True)
    np.save("data/train.npy", train)
    np.save("data/val.npy", val)
    meta = {
        "vocab_size": VS,
        "mode": args.mode,
        "max_tracks": args.max_tracks,
        "n_songs": n_songs,
        "n_train_songs": n_train,
        "n_val_songs": n_val_songs,
        "train_tokens": int(train.size),
        "val_tokens": int(val.size),
        "chunk_bars": CB,
        "bar_steps": BAR_STEPS,
        "source_dir": args.dir,
    }
    with open("data/meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    avg = int((train.size + val.size) / max(1, n_songs))
    print(f"\n[✓] {n_songs:,} 曲を変換 (スキップ {skipped:,} 曲)")
    print(f"    学習 {train.size:,} トークン / 検証 {val.size:,} トークン")
    print(f"    1曲あたり平均 {avg:,} トークン "
          f"(最短 {shortest:,} / 最長 {longest:,})")
    print(f"    語彙サイズ {VS} (mode={args.mode})")


if __name__ == "__main__":
    main()
