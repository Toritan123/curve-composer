"""
KaggleのGPUで学習を回す (~/.kaggle/kaggle.json にAPIの鍵を置いておく).

    python colab/kaggle_job.py upload   # データ・コード・途中の重みを非公開で送る
    python colab/kaggle_job.py start    # 最後の保存から学習を始める
    python colab/kaggle_job.py follow   # 終わるまで待ち、モデルと記録を手元へ
    python colab/kaggle_job.py pull     # 終わった学習の結果だけ取りに行く

始めたあとはKaggle側だけで進むので、Macを閉じても止まらない。
"""
import json
import os
import shutil
import subprocess
import sys
import time

from colab_job import BEST, BUNDLE, LAST, TRAIN, intact

NAME = "curve-composer-v4"
WORK = "colab_upload/kaggle"
OUT = f"{WORK}/output"
USER = json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"]

REMOTE = f"""
import glob, os, shutil, subprocess, sys, zipfile
import torch
if not torch.cuda.is_available():
    sys.exit("[!] GPUがありません")
print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_arch_list(), flush=True)
(torch.ones(8, 8, device="cuda") @ torch.ones(8, 8, device="cuda")).sum().item()
def find(name):
    hits = glob.glob(f"/kaggle/input/**/{{name}}", recursive=True)
    return hits[0] if hits else None
R = "/tmp/cc"
os.makedirs(R, exist_ok=True)
z = find("bundle_v4.zip")
if z:
    zipfile.ZipFile(z).extractall(R)
else:                                   # Kaggleはzipを自動で展開することがある
    meta = find("meta.json")
    shutil.copytree(os.path.dirname(os.path.dirname(meta)), R, dirs_exist_ok=True)
os.makedirs("/kaggle/working/checkpoints", exist_ok=True)
os.symlink("/kaggle/working/checkpoints", R + "/checkpoints")
last = find("last_gm_v4.pt")
if not last:
    sys.exit("[!] 途中の重みが見つかりません")
shutil.copy(last, R + "/{LAST}")
os.chdir(R)
with open("/kaggle/working/train.log", "w") as log:
    p = subprocess.Popen([sys.executable, "-u", "train.py", *"{TRAIN}".split()],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
        log.write(line); log.flush()
sys.exit(p.wait())
"""


def kaggle(*a, **k):
    return subprocess.run(["kaggle", *a], check=True, **k)


def upload():
    d = f"{WORK}/data"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for f in (BUNDLE, LAST):
        if not intact(f):
            raise SystemExit(f"[!] {f} が壊れています")
        os.link(f, f"{d}/{os.path.basename(f)}")
    with open(f"{d}/dataset-metadata.json", "w") as f:
        json.dump({"title": NAME, "id": f"{USER}/{NAME}",
                   "licenses": [{"name": "other"}]}, f)
    # --public を付けない限り非公開
    kaggle("datasets", "create", "-p", d)


def start():
    d = f"{WORK}/kernel"
    os.makedirs(d, exist_ok=True)
    with open(f"{d}/remote.py", "w", encoding="utf-8") as f:
        f.write(REMOTE)
    with open(f"{d}/kernel-metadata.json", "w") as f:
        json.dump({"id": f"{USER}/{NAME}-train", "title": f"{NAME}-train",
                   "code_file": "remote.py", "language": "python",
                   "kernel_type": "script", "is_private": True,
                   "enable_gpu": True, "enable_internet": False,
                   "dataset_sources": [f"{USER}/{NAME}"]}, f)
    # P100は新しいPyTorchで動かないことがあるのでT4を指定する
    kaggle("kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4")


def status():
    r = subprocess.run(["kaggle", "kernels", "status", f"{USER}/{NAME}-train"],
                       capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def follow():
    while True:
        s = status().upper()
        if any(w in s for w in ("COMPLETE", "ERROR", "CANCEL")) and "HTTP" not in s \
                and "CONNECTION" not in s:
            print(s, flush=True)
            break
        time.sleep(180)
    pull()
    return 0 if "COMPLETE" in s else 1


def pull():
    os.makedirs(OUT, exist_ok=True)
    kaggle("kernels", "output", f"{USER}/{NAME}-train", "-p", OUT, "-o")
    for f in (LAST, BEST):
        src = f"{OUT}/{f}"
        if os.path.exists(src) and intact(src):
            os.replace(src, f)
            print(f"回収: {f}", flush=True)
        else:
            print(f"[!] {f} は回収できませんでした", flush=True)


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    cmds = {"upload": upload, "start": start, "follow": follow, "pull": pull,
            "status": lambda: print(status())}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    sys.exit(cmds[sys.argv[1]]())
