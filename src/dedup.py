"""
曲の重複を見つけて、除去と「漏れのない」学習/検証分割を行う.

Lakh には同じ曲の別バージョンや、ほぼ同じMIDIの打ち直しが大量に入っている。
曲ファイル単位で無作為に分けると、検証曲の写しが学習側に残り、
検証lossが実力より良く出る。v3.0 では検証曲の29%が学習側と一部を共有していた
(全曲 0.832 / 重複のない曲だけ 0.844、±0.015)。

やり方:
  - 小節の頭から WINDOW トークン (約2小節) をハッシュし、曲の指紋とする
  - 指紋の大半が一致する曲は、長い方だけ残す
  - 少しでも指紋を共有する曲、同じ曲名の別版は、必ず同じ側に入れる

限界: 移調された版や、別人が一から打ち込んだ版は指紋では見つからない
(後者は曲名が分かる場合だけ keys で拾える)。
"""
import os
import random
import re

import numpy as np

WINDOW = 192          # 指紋1個の長さ (トークン)
MAX_SHARED = 20       # これより多くの曲にある指紋は定型句とみなして無視
DUP_RATIO = 0.5       # 短い方の指紋のこの割合以上が一致したら同じ曲
LINK_RATIO = 0.05     # この割合以上なら、別の曲でも同じ側に入れる

_MUL = (np.random.default_rng(0).integers(1, 2**63 - 1, size=WINDOW,
                                          dtype=np.uint64) | np.uint64(1))


def fingerprints(ids: np.ndarray, bar_id: int) -> np.ndarray:
    """曲の指紋 (重複なしのハッシュ列) を返す."""
    starts = np.flatnonzero(ids == bar_id)
    starts = starts[starts + WINDOW <= len(ids)]
    h = np.zeros(len(starts), dtype=np.uint64)
    for j in range(WINDOW):
        h += (ids[starts + j].astype(np.uint64) + np.uint64(7)) * _MUL[j]
    return np.unique(h)


def title_key(path: str) -> str:
    """'Artist/Song.2.mid' → 'artist/song'. 同じ曲の別版をまとめる鍵."""
    folder, name = os.path.split(path)
    stem = re.sub(r"\.\d+$", "", os.path.splitext(name)[0])
    return os.path.join(folder, stem).lower().strip()


def shared_pairs(prints: list[np.ndarray]):
    """指紋を共有する曲の組 (a, b, 共有数) を返す (a < b)."""
    n = len(prints)
    empty = np.zeros(0, dtype=np.int64)
    if not n or not sum(p.size for p in prints):
        return empty, empty, empty
    song = np.repeat(np.arange(n, dtype=np.int64), [p.size for p in prints])
    h = np.concatenate(prints)
    order = np.lexsort((song, h))
    h, song = h[order], song[order]
    # 定型句 (多くの曲に出る指紋) を捨てる
    first = np.flatnonzero(np.r_[True, h[1:] != h[:-1]])
    size = np.diff(np.r_[first, h.size])
    keep = np.repeat((size > 1) & (size <= MAX_SHARED), size)
    h, song = h[keep], song[keep]

    codes = []
    for d in range(1, MAX_SHARED):
        same = h[d:] == h[:-d]
        if not same.any():
            break
        codes.append(song[:-d][same] * n + song[d:][same])
    if not codes:
        return empty, empty, empty
    code, count = np.unique(np.concatenate(codes), return_counts=True)
    return code // n, code % n, count


def dedup_and_group(prints: list[np.ndarray], keys: list[str] | None = None):
    """
    (残す曲の真偽値, 曲ごとのグループ番号) を返す.

    同じグループの曲は、学習と検証に分けてはいけない。
    """
    n = len(prints)
    sizes = np.array([p.size for p in prints], dtype=np.int64)
    a, b, count = shared_pairs(prints)
    ratio = count / np.maximum(1, np.minimum(sizes[a], sizes[b]))

    near = [[] for _ in range(n)]
    for i, j in zip(a[ratio >= DUP_RATIO], b[ratio >= DUP_RATIO]):
        near[i].append(int(j))
        near[j].append(int(i))
    keep = np.zeros(n, dtype=bool)
    for i in np.argsort(-sizes, kind="stable"):     # 長い曲から残す
        keep[i] = not any(keep[j] for j in near[i])

    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(a[ratio >= LINK_RATIO], b[ratio >= LINK_RATIO]):
        parent[find(int(i))] = find(int(j))
    if keys is not None:
        seen = {}
        for i, k in enumerate(keys):
            parent[find(i)] = find(seen.setdefault(k, i))
    return keep, np.array([find(i) for i in range(n)], dtype=np.int64)


def split_groups(groups, val_frac: float, seed: int) -> np.ndarray:
    """グループを割らずに、曲数で val_frac 程度を検証に回す (真=検証)."""
    groups = np.asarray(groups)
    ids, inverse, size = np.unique(groups, return_inverse=True,
                                   return_counts=True)
    order = list(range(len(ids)))
    random.Random(seed).shuffle(order)
    target = max(1, int(len(groups) * val_frac))
    chosen, total = np.zeros(len(ids), dtype=bool), 0
    for g in order:
        if total >= target:
            break
        # 巨大なグループは検証を埋め尽くすので、学習側に置く
        if size[g] > max(1, target // 10):
            continue
        chosen[g] = True
        total += int(size[g])
    if not chosen.any() and len(ids) > 1:   # 大きなグループしか無い小さなデータ
        chosen[int(np.argmin(size))] = True
    return chosen[inverse]


def split_songs(ids: np.ndarray, bos_id: int) -> list[np.ndarray]:
    """連結済みのトークン列を曲ごとに切り分ける."""
    starts = np.flatnonzero(ids == bos_id)
    return [np.asarray(s) for s in np.split(ids, starts)[1:]]
