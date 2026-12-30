"""
LMD-full をColabのCPU環境でトークン化し、できた分から手元へ回収する.

    python colab/lmd_job.py          # 途中で切れたら、もう一度実行すれば続きから

元のMIDI (展開すると数GB) は手元に置かない。結果は data/lmd_tok/ に入る。
事前に `colab new -s lmd` と src.zip / skip_md5.txt / tokenize_lmd.py の送信が必要。
"""
import os
import subprocess
import time

S, DST = "lmd", "data/lmd_tok"
RUN = """
import os, subprocess, sys, zipfile
os.makedirs("/content/cc", exist_ok=True)
zipfile.ZipFile("/content/src.zip").extractall("/content/cc")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pretty_midi"], check=True)
subprocess.run(["pkill", "-f", "tokenize_lmd.py"])     # 接続が切れて残った前回分
p = subprocess.Popen([sys.executable, "-u", "/content/tokenize_lmd.py"],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="", flush=True)
code = p.wait()
print("EXIT", code, flush=True)
if code:
    raise RuntimeError("tokenize_lmd.py failed")
"""


def pull():
    r = subprocess.run(["colab", "ls", "-s", S, "/content/tok"],
                       capture_output=True, text=True)
    names = [w for w in r.stdout.split()
             if w.startswith("shard_") and w.endswith(".npz") and ".tmp" not in w]
    for n in sorted(names):
        dst = f"{DST}/{n}"
        if os.path.exists(dst):
            continue
        subprocess.run(["colab", "download", "-s", S, f"/content/tok/{n}",
                        dst + ".part"], capture_output=True)
        import zipfile
        try:
            ok = zipfile.ZipFile(dst + ".part").testzip() is None
        except (OSError, zipfile.BadZipFile):
            ok = False
        if ok:
            os.replace(dst + ".part", dst)
            print("回収", n, flush=True)


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    os.makedirs(DST, exist_ok=True)
    with open("colab_upload/lmd_remote.py", "w") as f:
        f.write(RUN)
    for attempt in range(6):            # 接続が切れたら、つなぎ直して続ける
        p = subprocess.Popen(["colab", "exec", "-s", S, "-f",
                              "colab_upload/lmd_remote.py", "--timeout", "0"])
        while p.poll() is None:
            try:
                p.wait(300)
            except subprocess.TimeoutExpired:
                pass
            pull()
        if p.returncode == 0:
            break
        print(f"[i] 接続が切れました。つなぎ直します ({attempt + 1}/6)", flush=True)
        time.sleep(30)
    print("終了", p.returncode)
    raise SystemExit(p.returncode)
