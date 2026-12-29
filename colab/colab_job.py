"""
MacからColabのGPUで学習の続きを回す (最初に一度 `colab sessions` でログインしておく).

    python colab/colab_job.py start    # GPUを借り、送って、最後の保存から続ける
    python colab/colab_job.py pull     # 途中のモデルと記録を手元へ
    python colab/colab_job.py stop     # 回収してからGPUを返す

無料版は途中でGPUを回収されることがある。もう一度 start すれば、
手元に回収済みの最後のチェックポイントから続く。
"""
import argparse
import os
import subprocess
import sys
import time
import zipfile

S = "curve"
R = "/content/cc"
BUNDLE = "colab_upload/curve-composer-colab/bundle.zip"
LAST, BEST = "checkpoints/last_gm_v3.pt", "checkpoints/model_gm_v3.pt"
TRAIN = ("--iters 15000 --batch_size 16 --accum 1 --block_size 1024 "
         "--lr 6e-4 --min_lr 6e-5 --warmup 500 --eval_every 500 --eval_iters 40 "
         "--eval_batch 4 --tag v3 --resume --amp")

REMOTE = f"""
import glob, os, shutil, subprocess, sys, zipfile
def join(name, dst):
    parts = sorted(glob.glob(f"/content/{{name}}.*of*"))
    if not parts or len(parts) != int(parts[0][-3:]):
        sys.exit(f"[!] {{name}} が揃っていません ({{len(parts)}}個)")
    with open(dst, "wb") as w:
        for p in parts:
            with open(p, "rb") as r:
                shutil.copyfileobj(r, w)
os.makedirs("{R}/checkpoints", exist_ok=True)
if not os.path.exists("{R}/train.py"):
    join("bundle.zip", "/content/bundle_all.zip")
    zipfile.ZipFile("/content/bundle_all.zip").extractall("{R}")
shutil.copy("/content/train.py", "{R}/train.py")     # バンドル作成後の修正を反映する
if not os.path.exists("{R}/{LAST}"):
    join("last.pt", "{R}/{LAST}")
os.chdir("{R}")
with open("train.log", "a") as log:
    # 前面で動かし続ける (カーネルが動作中の間は放置とみなされにくい)
    p = subprocess.Popen([sys.executable, "-u", "train.py", *"{TRAIN}".split()],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
        log.write(line); log.flush()
if p.wait():
    sys.exit(p.returncode)
"""


def colab(*a, check=True, **k):
    return subprocess.run(["colab", *a], check=check, **k)


def alive():
    r = colab("sessions", check=False, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("[!] Colabに接続できません\n" + (r.stderr or r.stdout)[-300:])
    return f"[{S}]" in r.stdout


def send(src, name, chunk=40_000_000):
    """分割して送る. 途中で切れても、送り終えた分は飛ばす."""
    have = colab("ls", "-s", S, "/content", capture_output=True, text=True).stdout.split()
    n = -(-os.path.getsize(src) // chunk)
    tmp = f"colab_upload/.{name}.chunk"
    with open(src, "rb") as f:
        for i in range(n):
            part = f"{name}.{i:03d}of{n:03d}"
            data = f.read(chunk)
            if part in have:
                continue
            with open(tmp, "wb") as g:
                g.write(data)
            for k in range(4):
                if colab("upload", "-s", S, tmp, f"/content/{part}",
                         check=False, capture_output=True).returncode == 0:
                    break
                time.sleep(5 * (k + 1))
            else:
                raise SystemExit(f"[!] {part} を送れませんでした. もう一度 start してください")
            print(f"送信 {name} {i+1}/{n}", flush=True)
    if os.path.exists(tmp):
        os.remove(tmp)


def intact(path):
    """保存途中のファイルを掴んでいないか (torchの保存形式はzip)."""
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


def pull():
    got = []
    for remote, local in ((LAST, LAST), (BEST, BEST),
                          ("train.log", "checkpoints/colab_v3.log")):
        tmp = local + ".part"
        r = colab("download", "-s", S, f"{R}/{remote}", tmp, check=False,
                  capture_output=True, text=True)
        ok = r.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp)
        if ok and (local.endswith(".log") or intact(tmp)):
            os.replace(tmp, local)      # 受け取りきって、壊れていなければ差し替える
            got.append(os.path.basename(local))
        elif os.path.exists(tmp):
            os.remove(tmp)
    print("回収:", ", ".join(got) or "なし", flush=True)


def start(gpu):
    if not alive():
        colab("new", "-s", S, "--gpu", gpu)
    send(BUNDLE, "bundle.zip")
    send(LAST, "last.pt")
    colab("upload", "-s", S, "train.py", "/content/train.py", capture_output=True)
    script = "colab_upload/remote.py"
    with open(script, "w", encoding="utf-8") as f:
        f.write(REMOTE)
    p = subprocess.Popen(["colab", "exec", "-s", S, "-f", script, "--timeout", "0"])
    while p.poll() is None:
        try:
            p.wait(600)
        except subprocess.TimeoutExpired:
            pass
        pull()
    if p.returncode == 0:
        colab("stop", "-s", S)          # 完走したら無料枠を無駄にしない
        print("[✓] 学習完了. GPUを返却しました")
    return p.returncode


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["start", "pull", "stop"])
    ap.add_argument("--gpu", default="T4")
    a = ap.parse_args()
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    if a.cmd == "start":
        sys.exit(start(a.gpu))
    if not alive():
        raise SystemExit("[i] 動いているセッションはありません")
    pull()
    if a.cmd == "stop":
        colab("stop", "-s", S)
