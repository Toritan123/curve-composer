"""
Colab側で動かす: LMD-full を展開せずに読み、トークン列にして小分けに保存する.

無作為な順で SHARD 曲ずつ処理するので、途中で止まっても
できた分はそのまま「偏りのない一部」として使える。再実行すると続きから進む。
/content/skip_md5.txt にあるMIDI (手元に同じものがある曲) は飛ばす。
"""
import os
import random
import subprocess
import sys
import tarfile
import time
from multiprocessing import Pool

import numpy as np

URL = "http://hog.ee.columbia.edu/craffel/lmd/lmd_full.tar.gz"
SIZE = 1_768_163_879
TGZ, TAR = "/content/lmd_full.tar.gz", "/content/lmd_full.tar"
OUT, SHARD = "/content/tok", 4000
sys.path.insert(0, "/content/cc")


def encode(job):
    offset, size = job
    import io
    import warnings
    warnings.filterwarnings("ignore")
    import signal
    from src.tokenizer_gm import encode_midi
    with open(TAR, "rb") as f:
        f.seek(offset)
        raw = f.read(size)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError()))
    signal.alarm(20)                    # 壊れたMIDIで止まり続けないように
    try:
        path = f"/dev/shm/{os.getpid()}.mid"
        with open(path, "wb") as g:
            g.write(raw)
        ids = encode_midi(path, max_tracks=5)
    except Exception:
        ids = []
    finally:
        signal.alarm(0)
    return np.asarray(ids, dtype=np.int16)


def main():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(TAR):
        subprocess.run(["curl", "-fsSL", "-C", "-", "--retry", "5",
                        "-o", TGZ, URL], check=True)
        assert os.path.getsize(TGZ) == SIZE, "ダウンロードが不完全です"
        subprocess.run(f"gzip -dc {TGZ} > {TAR}.part && mv {TAR}.part {TAR}",
                       shell=True, check=True)
    skip = set(open("/content/skip_md5.txt").read().split())
    jobs = []
    with tarfile.open(TAR) as t:
        for m in t:
            if m.isfile() and m.name.lower().endswith((".mid", ".midi")):
                # LMD-full のファイル名は中身のmd5
                if os.path.basename(m.name).split(".")[0] not in skip:
                    jobs.append((m.name, m.offset_data, m.size))
    jobs.sort()
    random.Random(0).shuffle(jobs)
    print(f"{len(jobs):,} 曲 (手元と同じ {len(skip):,} 曲を除外) "
          f"CPU {os.cpu_count()}", flush=True)
    t0, done = time.time(), 0
    with Pool(os.cpu_count()) as pool:
        for k in range(0, len(jobs), SHARD):
            path = f"{OUT}/shard_{k // SHARD:03d}.npz"
            if os.path.exists(path):
                continue
            part = jobs[k:k + SHARD]
            songs = [s for s in pool.imap(encode, [j[1:] for j in part], 16)
                     if s.size > 32]
            np.savez_compressed(path + ".tmp.npz", ids=np.concatenate(songs))
            os.replace(path + ".tmp.npz", path)
            done += len(part)
            print(f"{os.path.basename(path)} {len(songs)}曲 "
                  f"{sum(map(len, songs)) / 1e6:.1f}Mトークン  "
                  f"{done / (time.time() - t0):.1f}曲/秒  "
                  f"{os.path.getsize(path) / 1e6:.0f}MB", flush=True)


if __name__ == "__main__":
    main()
