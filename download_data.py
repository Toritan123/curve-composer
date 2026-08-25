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
    if os.path.isdir(dest) and os.listdir(dest) and not force:
        n = len([f for f in os.listdir(dest) if f.lower().endswith((".mid", ".midi"))])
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
    n = 0
    with zipfile.ZipFile(buf) as z:
        for info in z.infolist():
            nm = info.filename
            if not nm.lower().endswith((".mid", ".midi")):
                continue
            if ds["inner"] and not nm.startswith(ds["inner"]):
                continue
            if ds["skip"](nm):
                continue
            out = os.path.join(dest, os.path.basename(nm))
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
