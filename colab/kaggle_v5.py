"""
v5をKaggleで学習する: Lakh全曲をまとめ、移調を加えて v4 の続きから.

    python colab/kaggle_v5.py upload | start | status | follow

データの重複除去から採点までKaggle側で行う (メモリが約30GB要るため)。
~/.kaggle/kaggle.json にAPIの鍵を置いておくこと。データは非公開で送る。
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

from kaggle_job import USER, kaggle

DATA, RUN = "curve-composer-v5-data", "curve-composer-v5-train"
WORK, OUT = "colab_upload/kaggle/v5", "colab_upload/kaggle/v5_out"

REMOTE = r'''
import glob, os, re, shutil, subprocess, sys, time
T0 = time.time()
try:
    import pretty_midi
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pretty_midi"], check=True)
import torch
N = torch.cuda.device_count()
if not N:
    sys.exit("[!] GPUがありません")
print("GPU", N, torch.cuda.get_device_name(), flush=True)
OUT, PY = "/kaggle/working", sys.executable
def find(name):
    return sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
def run(cmd, log):
    return subprocess.Popen(cmd, stdout=open(f"{OUT}/{log}", "w"), stderr=subprocess.STDOUT)
def tail(log, n):
    print(f"== {log} ({(time.time() - T0) / 60:.0f}分)\n" + "".join(open(f"{OUT}/{log}", errors="replace").readlines()[-n:]), flush=True)
def must(cmd, log, n=6):
    code = run(cmd, log).wait()
    tail(log, 40 if code else n)
    if code:
        sys.exit(1)
R = "/tmp/cc"
shutil.copytree(os.path.dirname(find("train.py")[0]), R)
os.chdir(R)
os.makedirs(f"{OUT}/checkpoints", exist_ok=True)
os.symlink(f"{OUT}/checkpoints", "checkpoints")
V4 = find("model_gm_v4.pt")[0]
shards = find("shard_*.npz")
if not shards:                                   # npzが展開されていた場合
    shards = find("shard_*/ids.npy")
print("shard", len(shards), flush=True)
assert len(shards) == 41
must([PY, "prepare_data.py", "--mode", "gm", "--tokens", find("lakh_train.npy")[0], *shards,
      "--val_from", find("holdout.npy")[0], "--out", "data"], "prepare.log")
shutil.copy("data/meta.json", OUT)
BASE = [PY, "-u", "-m", "torch.distributed.run", "--nproc_per_node", str(N), "train.py",
        *("--batch_size 16 --accum 1 --block_size 1024 --n_layer 10 --n_head 8 --n_embd 512 "
          "--dropout 0.0 --eval_batch 4 --amp --transpose 3 --data_seed 5").split(), "--init_from", V4]
def table(log):
    return [l.split() for l in open(f"{OUT}/{log}", errors="replace") if re.match(r"\s*\d+\s+\d+\.\d+\s", l)]
must(BASE + "--iters 500 --eval_every 100 --eval_iters 1 --tag speed --lr 1e-5".split(), "speed.log")
t = table("speed.log")
sec = (float(t[-1][4][:-1]) - float(t[0][4][:-1])) * 60 / 400
left = 10.3 * 3600 - (time.time() - T0)          # 1回の上限12時間に余裕を残す
iters = int(min(72000, left / (sec * 1.05)) // 1000 * 1000)
print(f"{sec:.3f}秒/反復 → {iters}反復 (約{sec * iters / 3600:.1f}時間)", flush=True)
for f in glob.glob("checkpoints/*speed*"):
    os.remove(f)
p = run(BASE + f"--iters {iters} --eval_every 1000 --eval_iters 60 --tag v5 --lr 3e-4 --min_lr 3e-5 --warmup 500".split(), "train.log")
seen = 0
while p.poll() is None:
    time.sleep(20)
    if len(table("train.log")) > seen:
        seen = len(table("train.log")); tail("train.log", 1)
    if time.time() - T0 > 11.2 * 3600:
        print("[!] 時間切れ。最後の保存までで打ち切ります", flush=True); p.terminate(); p.wait(); break
tail("train.log", 5)
V5 = "checkpoints/model_gm_v5.pt"
ev = run([PY, "eval_loss.py", "--ckpt", V4, V5, "--data", "data/val.npy", "--n", "600"], "eval.log")
os.environ["OMP_NUM_THREADS"] = "1"
gen = []
for tag, ck in (("v4", V4), ("v5", V5)):
    g = [PY, "generate_gm.py", "--ckpt", ck, "--key", "C", "--bpm", "120", "--seed", "21", "--no_wav", "--device", "cpu"]
    gen.append(run(g + ["--n", "12", "--bars", "32", "--out", f"{OUT}/free_{tag}"], f"free_{tag}.log"))
    gen.append(run(g + ["--n", "8", "--form", "pop", "--out", f"{OUT}/form_{tag}"], f"form_{tag}.log"))
ev.wait(); tail("eval.log", 3)
for g in gen:
    g.wait()
print(f"合計 {(time.time() - T0) / 3600:.1f}時間", flush=True)
'''


def upload():
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    for f in sorted(glob.glob("data/lmd_tok/shard_*.npz")):
        os.link(f, f"{WORK}/{os.path.basename(f)}")
    os.link("checkpoints/model_gm_v4.pt", f"{WORK}/model_gm_v4.pt")
    os.link("data/holdout_v3.npy", f"{WORK}/holdout.npy")
    with zipfile.ZipFile(f"{WORK}/lakh.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write("data/v4_lakh/train.npy", "lakh_train.npy")
    with zipfile.ZipFile(f"{WORK}/code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["train.py", "prepare_data.py", "eval_loss.py", "generate_gm.py",
                  *sorted(glob.glob("src/*.py"))]:
            z.write(f)
    with open(f"{WORK}/dataset-metadata.json", "w") as f:
        json.dump({"title": DATA, "id": f"{USER}/{DATA}", "licenses": [{"name": "other"}]}, f)
    kaggle("datasets", "create", "-p", WORK)      # --public を付けない限り非公開


def start():
    d = f"{WORK}_kernel"
    os.makedirs(d, exist_ok=True)
    with open(f"{d}/remote.py", "w", encoding="utf-8") as f:
        f.write(REMOTE)
    with open(f"{d}/kernel-metadata.json", "w") as f:
        json.dump({"id": f"{USER}/{RUN}", "title": RUN, "code_file": "remote.py",
                   "language": "python", "kernel_type": "script", "is_private": True,
                   "enable_gpu": True, "enable_internet": True,
                   "dataset_sources": [f"{USER}/{DATA}"]}, f)
    kaggle("kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4")


def status():
    r = subprocess.run(["kaggle", "kernels", "status", f"{USER}/{RUN}"],
                       capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def follow():
    while True:
        s = status().upper()
        if any(f'STATUS.{w}' in s for w in ("COMPLETE", "ERROR", "CANCEL")):
            break
        time.sleep(300)
    print(s, flush=True)
    kaggle("kernels", "output", f"{USER}/{RUN}", "-p", OUT, "-o")


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    cmds = {"upload": upload, "start": start, "follow": follow,
            "status": lambda: print(status())}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    cmds[sys.argv[1]]()
