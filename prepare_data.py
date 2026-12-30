"""
data/midi/ 以下のMIDIを全てトークン化し、学習用データを作る.

使い方:
    ./.venv/bin/python prepare_data.py
    ./.venv/bin/python prepare_data.py --dir data/midi/pop909 --workers 8

出力:
    data/train.npy / data/val.npy   … トークンID列 (曲単位で分割)
    data/meta.json                  … 語彙サイズなどの情報

ほぼ同じ曲は1つだけ残し、似た曲や同じ曲名の別版は必ず学習/検証の同じ側に
入れる (src/dedup.py)。写しが両側にあると検証lossが実力より良く出るため。
"""
import argparse
import glob
import json
import os
import random
import time
from multiprocessing import Pool

import numpy as np

from src.dedup import (dedup_and_group, fingerprints, split_groups,
                       split_songs, title_key)
from src.tokenizer import BAR_ID, BAR_STEPS, BOS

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
    ap.add_argument("--dir", default=None,
                    help="MIDIを探すフォルダ (既定 data/midi)")
    ap.add_argument("--tokens", nargs="+", default=[], metavar="FILE",
                    help="変換済みの .npy/.npz もまとめる. "
                         "--dir を省くとこれだけを使う")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--mode", default="piano", choices=["piano", "gm"],
                    help="piano=全パートを1本に統合 / gm=GMマルチトラック")
    ap.add_argument("--max_tracks", type=int, default=5,
                    help="gmモードで残す最大パート数")
    ap.add_argument("--limit", type=int, default=0,
                    help="使う曲数の上限 (0=全部). 大きすぎるコーパス向け")
    ap.add_argument("--out", default="data", help="保存先フォルダ")
    ap.add_argument("--val_from", default=None, metavar="NPY",
                    help="この曲を検証に固定し、似た曲を学習から外す "
                         "(別のモデルと同じ曲で比べるため)")
    args = ap.parse_args()

    if args.dir is None and not args.tokens:
        args.dir = "data/midi"
    paths = []
    for ext in ("*.mid", "*.midi", "*.MID") if args.dir else ():
        paths += glob.glob(os.path.join(args.dir, "**", ext), recursive=True)
    paths = sorted(set(paths))
    if not paths and not args.tokens:
        print(f"[!] {args.dir}/ にMIDIがありません。")
        return

    if args.limit and len(paths) > args.limit:
        random.Random(args.seed).shuffle(paths)
        paths = sorted(paths[:args.limit])

    if args.mode == "gm":
        from src.tokenizer_gm import VOCAB_SIZE as VS, CHUNK_BARS as CB
        from src.tokenizer_gm import BAR_ID as bar_id, BOS as bos_id
    else:
        from src.tokenizer import VOCAB_SIZE as VS, CHUNK_BARS as CB
        bar_id, bos_id = BAR_ID, BOS

    print(f"{len(paths)} 個のMIDIを {args.workers} プロセスで変換します "
          f"(mode={args.mode})…")
    songs, prints, keys = [], [], []
    if args.val_from:
        songs = split_songs(np.load(args.val_from), bos_id)
        prints = [fingerprints(x, bar_id) for x in songs]
        keys = [f"\0val{i}" for i in range(len(songs))]
    n_fixed = len(songs)
    for f in args.tokens:
        data = np.load(f)
        part = split_songs(data["ids"] if f.endswith(".npz") else data, bos_id)
        songs += part
        prints += [fingerprints(x, bar_id) for x in part]
        keys += [f"\0{f}:{i}" for i in range(len(part))]
        print(f"  {f}: {len(part):,} 曲", flush=True)
    skipped, done, tokens = 0, 0, 0
    t0 = time.time()
    with Pool(args.workers, initializer=_init_worker,
              initargs=(args.mode, args.max_tracks)) as pool:
        # imap で1曲ずつ受け取る。map だと全曲ぶんを一度に抱えることになる。
        # 順番を保つので、同じ入力と seed なら分割も毎回同じになる。
        for path, ids in zip(paths, pool.imap(_encode_one, paths,
                                              chunksize=8)):
            done += 1
            if ids.size > 32:
                songs.append(ids)
                prints.append(fingerprints(ids, bar_id))
                keys.append(title_key(path))
                tokens += ids.size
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

    # 重複を除き、似た曲が両側に分かれないように分割
    keep, groups = dedup_and_group(prints, keys)
    prints.clear()
    fixed = np.arange(len(songs)) < n_fixed
    if n_fixed:
        is_val = fixed
        related = ~fixed & np.isin(groups, groups[fixed])
        keep = (keep | fixed) & ~related
        print(f"  検証用の {n_fixed:,} 曲に似た {int(related.sum()):,} 曲を"
              f"学習から外しました")
    else:
        is_val = np.zeros(len(songs), dtype=bool)
        kept = np.flatnonzero(keep)
        is_val[kept] = split_groups(groups[kept], args.val_frac, args.seed)
    n_dup = int((~keep).sum())
    lengths = [int(songs[i].size) for i in np.flatnonzero(keep)]
    shortest, longest = min(lengths), max(lengths)
    print(f"  重複などで除いた曲: {n_dup:,} / {len(songs):,}")
    val_songs = [songs[i] for i in np.flatnonzero(keep & is_val)]
    train_songs = [songs[i] for i in np.flatnonzero(keep & ~is_val)]
    if not val_songs or not train_songs:
        print("[!] 似ていない曲が2曲以上ないと、学習と検証に分けられません。")
        return

    # 曲数は連結する前に控えておく (下で配列を捨てるため)
    n_train, n_val_songs = len(train_songs), len(val_songs)
    n_songs = n_train + n_val_songs

    # concatenate は元の配列と結果の両方をメモリに置くので、
    # 連結し終えたぶんから元を捨てていく (8GB機で4万曲を通すため)。
    val = np.concatenate(val_songs)
    val_songs.clear()
    train = np.concatenate(train_songs)
    train_songs.clear()
    songs.clear()

    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, "train.npy"), train)
    np.save(os.path.join(args.out, "val.npy"), val)
    meta = {
        "vocab_size": VS,
        "mode": args.mode,
        "max_tracks": args.max_tracks,
        "n_songs": n_songs,
        "n_removed_duplicates": n_dup,
        "n_train_songs": n_train,
        "n_val_songs": n_val_songs,
        "train_tokens": int(train.size),
        "val_tokens": int(val.size),
        "chunk_bars": CB,
        "bar_steps": BAR_STEPS,
        "source_dir": args.dir,
        "source_tokens": args.tokens,
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    avg = int((train.size + val.size) / max(1, n_songs))
    print(f"\n[✓] {n_songs:,} 曲を変換 (スキップ {skipped:,} 曲)")
    print(f"    学習 {train.size:,} トークン / 検証 {val.size:,} トークン")
    print(f"    1曲あたり平均 {avg:,} トークン "
          f"(最短 {shortest:,} / 最長 {longest:,})")
    print(f"    語彙サイズ {VS} (mode={args.mode})")


if __name__ == "__main__":
    main()
