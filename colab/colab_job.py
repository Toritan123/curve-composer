"""
MacからColabのGPUで学習を回す (最初に一度 `colab sessions` でログインしておく).

    python colab/colab_job.py bundle   # data/v4 とコードを1つにまとめる
    python colab/colab_job.py bench    # モデルの大きさごとの速さを測る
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
DATA = "data/v4"
BUNDLE = "colab_upload/bundle_v4.zip"
LAST, BEST = "checkpoints/last_gm_v4.pt", "checkpoints/model_gm_v4.pt"
LOG = "checkpoints/colab_v4.log"
TRAIN = ("--iters 40000 --batch_size 16 --accum 1 --block_size 1024 "
         "--n_layer 10 --n_head 8 --n_embd 512 --dropout 0.0 "
         "--lr 5e-4 --min_lr 5e-5 --warmup 1000 --eval_every 1000 "
         "--eval_iters 60 --eval_batch 4 --tag v4 --resume --amp")

BENCH = """
import os, sys, time
os.chdir("/content/cc"); sys.path.insert(0, ".")
import torch
from src.model import GPT, GPTConfig
from train import _grad_scaler
print(torch.cuda.get_device_name(), flush=True)
x = torch.randint(3, 339, (16, 1025), device="cuda")
for layers, dim, heads in ((6, 384, 8), (8, 512, 8), (10, 512, 8), (10, 640, 10)):
    torch.cuda.reset_peak_memory_stats()
    m = GPT(GPTConfig(vocab_size=339, block_size=1024, n_layer=layers,
                      n_head=heads, n_embd=dim, dropout=0.0)).cuda()
    o = torch.optim.AdamW(m.parameters(), lr=3e-4); sc = _grad_scaler(True)
    for i in range(23):
        if i == 3:
            torch.cuda.synchronize(); t = time.time()
        o.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            _, l = m(x[:, :-1], x[:, 1:])
        sc.scale(l).backward(); sc.step(o); sc.update()
    torch.cuda.synchronize(); d = (time.time() - t) / 20
    print(f"{layers}層 {dim}次元 {m.num_params()/1e6:.1f}M  {d:.3f}秒/反復  "
          f"3万反復で{d*30000/3600:.1f}時間  "
          f"メモリ{torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
    del m, o, sc
"""

REMOTE = f"""
import glob, os, shutil, subprocess, sys, zipfile
def join(name, dst):
    parts = sorted(glob.glob(f"/content/{{name}}.*of*"))
    if not parts and name == "last.pt":
        return print("最初から学習します", flush=True)
    if not parts or len(parts) != int(parts[0][-3:]):
        sys.exit(f"[!] {{name}} が揃っていません ({{len(parts)}}個)")
    with open(dst, "wb") as w:
        for p in parts:
            with open(p, "rb") as r:
                shutil.copyfileobj(r, w)
os.makedirs("{R}/checkpoints", exist_ok=True)
if not os.path.exists("{R}/data/meta.json"):
    join("bundle.zip", "/content/bundle_all.zip")
    zipfile.ZipFile("/content/bundle_all.zip").extractall("{R}")
shutil.copy("/content/train.py", "{R}/train.py")     # バンドル作成後の修正を反映する
if not os.path.exists("{R}/{LAST}"):
    join("last.pt", "{R}/{LAST}")
os.chdir("{R}")
subprocess.run(["pkill", "-f", "train.py"])     # 接続が切れて残った前回分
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


def pull(weights=True):
    got = []
    files = [("train.log", LOG)]
    if weights:
        files += [(LAST, LAST), (BEST, BEST)]
    for remote, local in files:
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


def bundle():
    with zipfile.ZipFile(BUNDLE, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(os.listdir("src")):
            if f.endswith(".py"):
                z.write(f"src/{f}")
        z.write("train.py")
        for f in ("train.npy", "val.npy", "meta.json"):
            z.write(f"{DATA}/{f}", f"data/{f}")
    print(f"{BUNDLE}: {os.path.getsize(BUNDLE) / 1e6:.0f}MB")


def bench(gpu):
    """データなしで速さだけ測る. コードは start でも使うので残しておく."""
    if not alive():
        colab("new", "-s", S, "--gpu", gpu)
    tmp = "colab_upload/code.zip"
    with zipfile.ZipFile(tmp, "w") as z:
        for f in ("src/__init__.py", "src/model.py", "train.py"):
            if os.path.exists(f):
                z.write(f)
    colab("upload", "-s", S, tmp, "/content/code.zip", capture_output=True)
    with open("colab_upload/bench.py", "w", encoding="utf-8") as f:
        f.write('import zipfile\nzipfile.ZipFile("/content/code.zip")'
                '.extractall("/content/cc")\n' + BENCH)
    return colab("exec", "-s", S, "-f", "colab_upload/bench.py",
                 "--timeout", "600", check=False).returncode


def rent(gpu, tries=36, wait=300):
    """GPUを借りる. 混んでいて空きが無い (503) ときは、空くまで待って借り直す."""
    for k in range(tries):
        if alive() or colab("new", "-s", S, "--gpu", gpu, check=False).returncode == 0:
            return
        print(f"[i] {time.strftime('%H:%M')} GPUの空きがありません。"
              f"{wait // 60}分後に試します ({k + 1}/{tries})", flush=True)
        time.sleep(wait)
    raise SystemExit("[!] GPUを借りられませんでした。時間をおいて start してください")


def start(gpu, wait=5):
    # 合計でおよそ14時間 (5分間隔なら3時間) まで待つ
    rent(gpu, tries=36 if wait <= 5 else 14 * 60 // wait, wait=wait * 60)
    send(BUNDLE, "bundle.zip")
    if os.path.exists(LAST):
        send(LAST, "last.pt")
    colab("upload", "-s", S, "train.py", "/content/train.py", capture_output=True)
    script = "colab_upload/remote.py"
    with open(script, "w", encoding="utf-8") as f:
        f.write(REMOTE)
    for attempt in range(6):
        code = follow(script)
        if code == 0:
            colab("stop", "-s", S)      # 完走したら無料枠を無駄にしない
            print("[✓] 学習完了. GPUを返却しました")
            return 0
        time.sleep(30)
        if not alive():
            print("[!] GPUを回収されました. もう一度 start すれば続きから学習します")
            return code
        # GPUは残っていて接続だけ切れた場合. 最後の保存から続ける
        print(f"[i] 接続が切れました。つなぎ直します ({attempt + 1}/6)", flush=True)
    return code


def follow(script):
    """学習を動かし、終わるまで途中のモデルを回収し続ける."""
    p = subprocess.Popen(["colab", "exec", "-s", S, "-f", script, "--timeout", "0"])
    tick = 0
    while p.poll() is None:
        try:
            p.wait(600)
        except subprocess.TimeoutExpired:
            pass
        tick += 1
        # 再開用の保存は約390MBあるので、30分ごと (と終了時) だけ回収する
        pull(weights=tick % 3 == 0 or p.poll() is not None)
    return p.returncode


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["bundle", "bench", "start", "pull", "stop"])
    ap.add_argument("--gpu", default="T4")
    ap.add_argument("--wait", type=int, default=5,
                    help="GPUに空きが無いとき、何分おきに試すか")
    a = ap.parse_args()
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    if a.cmd == "bundle":
        sys.exit(bundle())
    if a.cmd == "bench":
        sys.exit(bench(a.gpu))
    if a.cmd == "start":
        sys.exit(start(a.gpu, a.wait))
    if not alive():
        raise SystemExit("[i] 動いているセッションはありません")
    pull()
    if a.cmd == "stop":
        colab("stop", "-s", S)
