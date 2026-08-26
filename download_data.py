"""
学習用のMIDIデータセットをダウンロードする.

    ./.venv/bin/python download_data.py            # POP909 (既定)
    ./.venv/bin/python download_data.py --list     # 選べるデータセット一覧

このリポジトリには音楽データを含めていない (配布元の規約に従うため)。
ダウンロード後は prepare_data.py -> train.py の順に進む。
"""
import argparse
import io
import os
import sys
import tarfile
import urllib.request
import zipfile

DATASETS = {
    "pop909": {
        "url": "https://codeload.github.com/music-x-lab/POP909-Dataset/zip/refs/heads/master",
        "inner": "POP909-Dataset-master/POP909/",
        "dest": "data/midi/pop909",
        "desc": "909曲のポップス(ピアノ編曲). 調性が明確で学習しやすい (約47MB)",
        "skip": lambda name: "/versions/" in name or "-v" in os.path.basename(name),
        "home": "https://github.com/music-x-lab/POP909-Dataset",
    },
    "lakh": {
        "url": "http://hog.ee.columbia.edu/craffel/lmd/clean_midi.tar.gz",
        "inner": "",
        "dest": "data/midi/lakh",
        "desc": "実GMマルチトラック 17,256曲. GMモードの学習用 (約223MB)",
        "skip": lambda name: False,
        "home": "https://colinraffel.com/projects/lmd/",
    },
    "maestro": {
        "url": "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip",
        "inner": "",
        "dest": "data/midi/maestro",
        "desc": "クラシックピアノの実演奏 1276曲. 表現豊かだがテンポが揺れる (約56MB)",
        "skip": lambda name: False,
        "home": "https://magenta.tensorflow.org/datasets/maestro",
    },
}


def human(n):
    return f"{n/1048576:.1f}MB"


def download(name: str, force: bool = False):
    ds = DATASETS[name]
    dest = ds["dest"]
    if os.path.isdir(dest) and not force:
        # サブフォルダも数える (Lakhは曲名フォルダに分かれている)
        n = sum(1 for _, _, fs in os.walk(dest)
                for f in fs if f.lower().endswith((".mid", ".midi")))
        if n:
            print(f"[i] {dest} に既に {n} 曲あります (--force で再取得)")
            return dest

    print(f"{name} を取得します: {ds['desc']}")
    print(f"  配布元: {ds['home']}")
    print(f"  ダウンロード中… (数分かかることがあります)")

    buf = io.BytesIO()
    with urllib.request.urlopen(ds["url"], timeout=120) as r:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            buf.write(chunk)
            got += len(chunk)
            bar = f"    {human(got)}" + (f" / {human(total)}" if total else "")
            sys.stdout.write("\r" + bar)
            sys.stdout.flush()
    print()

    os.makedirs(dest, exist_ok=True)
    buf.seek(0)
    n = 0

    def want(nm):
        if not nm.lower().endswith((".mid", ".midi")):
            return False
        if ds["inner"] and not nm.startswith(ds["inner"]):
            return False
        return not ds["skip"](nm)

    if ds["url"].endswith((".tar.gz", ".tgz")):
        # 曲名フォルダごと展開する (同名ファイルの衝突を避けるため)
        with tarfile.open(fileobj=buf, mode="r:gz") as tf:
            for m in tf:
                if not m.isfile() or not want(m.name):
                    continue
                parts = m.name.split("/")
                sub = parts[-2] if len(parts) > 1 else ""
                outdir = os.path.join(dest, sub)
                os.makedirs(outdir, exist_ok=True)
                src = tf.extractfile(m)
                if src is None:
                    continue
                with open(os.path.join(outdir, parts[-1]), "wb") as dst:
                    dst.write(src.read())
                n += 1
    else:
        with zipfile.ZipFile(buf) as z:
            for info in z.infolist():
                if not want(info.filename):
                    continue
                out = os.path.join(dest, os.path.basename(info.filename))
                with z.open(info) as src, open(out, "wb") as dst:
                    dst.write(src.read())
                n += 1
    print(f"[✓] {n} 曲を {dest}/ に展開しました")
    print(f"    次は: ./.venv/bin/python prepare_data.py")
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="pop909", choices=list(DATASETS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for k, v in DATASETS.items():
            print(f"  {k:10s} {v['desc']}")
            print(f"  {'':10s} {v['home']}")
        return
    download(args.dataset, args.force)


if __name__ == "__main__":
    main()
