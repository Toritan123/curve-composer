"""
GPTを学習する.

使い方:
    ./.venv/bin/python train.py                    # 既定設定
    ./.venv/bin/python train.py --iters 12000      # 長めに学習
    ./.venv/bin/python train.py --resume           # 続きから
    python -m torch.distributed.run --nproc_per_node 2 train.py ...   # GPU 2枚

出力 (mode は data/meta.json による):
    checkpoints/model_<mode>.pt   … 検証lossが最良の重み
    checkpoints/last_<mode>.pt    … 直近の重み (再開用)
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

from src.model import GPT, GPTConfig

# torchrun で起動したときの番号と台数. ふつうに起動すれば 0番 / 1台
RANK = int(os.environ.get("RANK", 0))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))

# 保存先はモードごとに分ける。ピアノ用とGM用は語彙が違うため、
# 同じ名前に書くと取り違えて意味のない曲が出る。
def ckpt_paths(mode: str) -> tuple[str, str]:
    return f"checkpoints/model_{mode}.pt", f"checkpoints/last_{mode}.pt"


def get_device():
    if WORLD > 1:                # 複数台は CUDA 用. 無ければCPUで動作確認だけできる
        if torch.cuda.is_available():
            torch.cuda.set_device(LOCAL_RANK)
            return "cuda"
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def make_batch_sampler(data: np.ndarray, block_size: int, batch_size: int,
                       device: str, seed: int = 0, transpose: int = 0):
    """
    学習データからランダムな窓を切り出すサンプラを作る.

    transpose=N なら、窓ごとに -N〜+N 半音のどれかへ移調する (GMモード用)。
    """
    rng = np.random.default_rng(seed)
    n = len(data) - block_size - 1
    if transpose:
        from src.augment import LOOKBACK, transpose_windows

    def sample():
        if transpose:
            ix = rng.integers(LOOKBACK, n, size=batch_size)
            wide = ix[:, None] + np.arange(-LOOKBACK, block_size + 1)[None, :]
            shifts = rng.integers(-transpose, transpose + 1, size=batch_size)
            chunk = transpose_windows(data[wide].astype(np.int64), shifts)
            return to_xy(chunk)
        ix = rng.integers(0, n, size=batch_size)
        # 窓をまとめて取り出す (行ごとに開始位置が違う)
        offs = ix[:, None] + np.arange(block_size + 1)[None, :]
        return to_xy(data[offs].astype(np.int64))

    def to_xy(chunk):
        # ascontiguousarray は必須。chunk[:, :-1] は非連続なビューであり、
        # そのまま torch.from_numpy(...).to("mps") するとGPU転送で
        # 中身が壊れる (実測で83%のトークンが別の値になった)。
        # 壊れ方が「xにyが混入する」形になるため、モデルは入力をコピー
        # するだけで正解でき、lossだけが下がって学習が成立しない。
        x = torch.from_numpy(np.ascontiguousarray(chunk[:, :-1]))
        y = torch.from_numpy(np.ascontiguousarray(chunk[:, 1:]))
        return x.to(device), y.to(device)

    return sample


def assert_batch_is_sane(x, y, vocab_size: int):
    """
    バッチが壊れていないことを実際のデバイス上で確認する.

    非連続テンソルのGPU転送で中身が壊れる事故を早期に検出するための検査。
    学習開始前に一度だけ実行する。
    """
    bad = ((x < 0) | (x >= vocab_size)).sum().item()
    if bad:
        raise RuntimeError(f"入力に語彙範囲外のトークンが {bad} 個あります")
    # 次トークン予測なので、xを1つずらしたものがyと一致するはず
    if not torch.equal(x[:, 1:], y[:, :-1]):
        raise RuntimeError(
            "x と y がずれていません。データ転送でテンソルが壊れています "
            "(非連続メモリをGPUへ送っていないか確認してください)")
    if torch.equal(x, y):
        raise RuntimeError("x と y が同一です。これでは入力をコピーするだけで正解できます")


def _native_bf16() -> bool:
    """
    GPUがbf16を本当に持っているか.

    新しい torch はエミュレーションも「対応」に数えるため、持っていない
    T4 でも True になる。実測では fp16 の0.139秒/反復に対し0.804秒/反復と
    5.8倍遅いので、ハードウェア対応だけを見る。
    """
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:               # この引数が無い古い torch
        return torch.cuda.is_bf16_supported()


def _grad_scaler(enabled: bool):
    """fp16用の勾配スケーラ. torch 2.3 で置き場所が変わったので両対応にする."""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def lr_at(it, warmup, total, lr, min_lr):
    """ウォームアップ後にコサインで減衰させる学習率."""
    if it < warmup:
        return lr * (it + 1) / warmup
    if it > total:
        return min_lr
    r = (it - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (1 + math.cos(math.pi * r)) * (lr - min_lr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2, help="勾配の蓄積回数")
    ap.add_argument("--block_size", type=int, default=512)
    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--n_embd", type=int, default=384)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min_lr", type=float, default=6e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_iters", type=int, default=40)
    ap.add_argument("--eval_batch", type=int, default=None,
                    help="検証のバッチ数 (省略時は --batch_size). 途中から別の"
                         "バッチ数で再開するときは元の値を指定すると、前後で"
                         "同じ区間の val loss を比べられる")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init_from", default=None, metavar="CKPT",
                    help="重みだけ引き継いで学習を始める (微調整用). "
                         "最適化状態と反復回数は引き継がない")
    ap.add_argument("--tag", default=None,
                    help="保存名の接尾辞. 例 --tag jpop で model_gm_jpop.pt")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--amp", action="store_true",
                    help="CUDAで混合精度を使う (bf16が使えればbf16, なければfp16). "
                         "MPS/CPUでは何もしない")
    ap.add_argument("--transpose", type=int, default=0, metavar="N",
                    help="学習中に -N〜+N 半音へランダムに移調する (GMモード用)")
    ap.add_argument("--data_seed", type=int, default=0,
                    help="学習で見る場所を変える. 検証の区間は --seed だけで決まる")
    args = ap.parse_args()
    if WORLD > 1:
        torch.distributed.init_process_group(
            "nccl" if torch.cuda.is_available() else "gloo")
        if RANK:                         # 表示と保存は0番だけが行う
            sys.stdout = open(os.devnull, "w")

    if not os.path.exists("data/train.npy"):
        print("[!] data/train.npy がありません。先に prepare_data.py を実行してください。")
        return

    torch.manual_seed(args.seed)
    # 4億トークン級だと配列だけで数百MBある。mmapで開いて、実際に
    # 使う窓だけをOSに読ませる (8GB機でスワップに落とさないため)。
    train_data = np.load("data/train.npy", mmap_mode="r")
    val_data = np.load("data/val.npy", mmap_mode="r")
    meta = json.load(open("data/meta.json"))
    mode = meta.get("mode", "piano")
    if args.transpose and mode != "gm":
        raise SystemExit("[!] --transpose は GM モード専用です")
    CKPT_BEST, CKPT_LAST = ckpt_paths(mode + (f"_{args.tag}" if args.tag else ""))
    device = get_device()

    print(f"device={device}  学習{train_data.size:,}トークン "
          f"検証{val_data.size:,}トークン  語彙{meta['vocab_size']} (mode={mode})")

    # 混合精度はCUDAのときだけ使う。MPSでは過去にGPU転送でデータが壊れた
    # 経緯があるので、Mac側の経路には一切手を入れない。
    use_amp = args.amp and device == "cuda"
    amp_dtype = None
    if use_amp:
        amp_dtype = torch.bfloat16 if _native_bf16() else torch.float16
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"混合精度: {str(amp_dtype).replace('torch.', '')}")
    elif args.amp:
        print(f"[i] --amp は CUDA 専用です。{device} では単精度のまま学習します")
    autocast = (lambda: torch.autocast("cuda", dtype=amp_dtype)) if use_amp \
        else contextlib.nullcontext
    # fp16 は小さい勾配が0に潰れるので、損失を拡大してから逆伝播する。
    # bf16 は指数部が単精度と同じなので不要。無効時は何もしない素通しになる。
    scaler = _grad_scaler(enabled=use_amp and amp_dtype == torch.float16)

    cfg = GPTConfig(vocab_size=meta["vocab_size"], block_size=args.block_size,
                    n_layer=args.n_layer, n_head=args.n_head,
                    n_embd=args.n_embd, dropout=args.dropout)
    model = GPT(cfg).to(device)
    print(f"モデル: {model.num_params()/1e6:.2f}M パラメータ "
          f"({cfg.n_layer}層 {cfg.n_embd}次元 文脈{cfg.block_size})")

    # LayerNorm やバイアスには weight decay をかけない
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    start_it, best = 0, float("inf")
    if args.init_from:
        # 微調整: 既存モデルの重みだけ読み込み、学習は最初から数え直す
        src = torch.load(args.init_from, map_location=device)
        if src["cfg"]["vocab_size"] != cfg.vocab_size:
            raise SystemExit(
                f"[!] 語彙が違います ({src['cfg']['vocab_size']} と {cfg.vocab_size})。"
                f"同じモード同士でないと微調整できません。")
        if src["cfg"]["block_size"] != cfg.block_size:
            raise SystemExit(
                f"[!] 文脈長が違います ({src['cfg']['block_size']} と {cfg.block_size})。"
                f"--block_size {src['cfg']['block_size']} を指定してください。")
        model.load_state_dict(src["model"])
        print(f"[i] {args.init_from} の重みから微調整を開始 "
              f"(元は {src.get('iter','?')}反復)")
    if args.resume and os.path.exists(CKPT_LAST):
        ck = torch.load(CKPT_LAST, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_it = ck.get("iter", 0)
        best = ck.get("best", float("inf"))
        print(f"[i] {start_it} 反復目から再開 (best val {best:.4f})")

    get_train = make_batch_sampler(train_data, args.block_size,
                                   args.batch_size, device,
                                   args.seed + args.data_seed + 1000 * RANK,
                                   transpose=args.transpose)

    # 実デバイス上でバッチが壊れていないか確認してから学習に入る
    _x, _y = get_train()
    assert_batch_is_sane(_x, _y, meta["vocab_size"])
    print(f"バッチ検査OK ({device} 上で x/y の整合を確認)")
    del _x, _y

    @torch.no_grad()
    def evaluate():
        """
        検証lossを測る.

        サンプラを毎回同じ種で作り直し、常に「同じ区間」で測る。
        こうしないと評価のたびに違う箇所を見ることになり、
        値が上下して最良チェックポイントの選択が運任せになる。

        --amp でも検証は単精度のまま行う。途中まで Mac (単精度) で学習し、
        続きを GPU で学習したときに、前後の val loss を同じ物差しで
        比べられるようにするため (最良モデルの判定がずれない)。
        """
        get_val = make_batch_sampler(val_data, args.block_size,
                                     args.eval_batch or args.batch_size,
                                     device, args.seed + 1)
        model.eval()
        tot = 0.0
        for _ in range(args.eval_iters):
            x, y = get_val()
            _, loss = model(x, y)
            tot += loss.item()
        model.train()
        return tot / args.eval_iters

    os.makedirs("checkpoints", exist_ok=True)
    model.train()
    # 勾配を全台で平均する包み. 保存と検証には中身の model をそのまま使う
    net = torch.nn.parallel.DistributedDataParallel(model) if WORLD > 1 else model
    t0 = time.time()
    print(f"\n{'iter':>6} {'train':>8} {'val':>8} {'lr':>9} {'経過':>8} {'残り':>8}")
    print("-" * 52)

    for it in range(start_it, args.iters):
        lr = lr_at(it, args.warmup, args.iters, args.lr, args.min_lr)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        tr_loss = 0.0
        for _ in range(args.accum):
            x, y = get_train()
            with autocast():
                _, loss = net(x, y)
            scaler.scale(loss / args.accum).backward()
            tr_loss += loss.item() / args.accum
        scaler.unscale_(opt)          # 勾配を元の大きさに戻してから切り詰める
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if RANK == 0 and ((it + 1) % args.eval_every == 0
                          or it == args.iters - 1):
            vl = evaluate()
            el = time.time() - t0
            done = it + 1 - start_it
            eta = el / done * (args.iters - start_it - done)
            print(f"{it+1:6d} {tr_loss:8.4f} {vl:8.4f} {lr:9.2e} "
                  f"{el/60:7.1f}m {eta/60:7.1f}m")
            # best を更新してから last.pt を書く。順序が逆だと再開時に
            # 古い best を引き継ぎ、より悪い重みで model.pt を上書きしうる。
            if vl < best:
                best = vl
                torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(),
                            "iter": it + 1, "val_loss": vl,
                            "mode": mode}, CKPT_BEST)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "cfg": cfg.to_dict(), "iter": it + 1, "best": best,
                        "mode": mode}, CKPT_LAST)

    if WORLD > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    print(f"\n[✓] 学習完了  最良 val loss = {best:.4f}  "
          f"(パープレキシティ {math.exp(best):.2f})")
    print(f"    保存: {CKPT_BEST}")


if __name__ == "__main__":
    main()
