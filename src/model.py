"""
小さなGPT (デコーダのみのTransformer).

「これまでのトークン列」から「次のトークン」を予測することだけを学習する。
音楽用に小さめ (数M〜十数Mパラメータ) にしてあり、8GBのMacでも学習できる。

生成時に `logit_fn` を渡せるのが特徴で、これを使って
「調から外れた音を禁止する」「盛り上がりを操作する」といった
音楽理論に基づく介入を、再学習なしで行える (src/steering.py 参照)。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 512
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 384
    dropout: float = 0.1

    def to_dict(self):
        return asdict(self)


class CausalSelfAttention(nn.Module):
    """未来を見ない自己注意. PyTorchの高速カーネルを使う."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_dropout = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x, past=None, use_cache=False):
        """
        past: (k, v) これまでの鍵と値. 生成時に使い回して計算量を減らす.
        """
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, n_head, T, head_dim) の形に並べ替える
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)

        # is_causal はクエリと鍵の長さが等しい前提のマスクを作る。
        # キャッシュ利用時はクエリが1個で過去すべてを見てよいので使わない。
        causal = past is None and T > 1
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal,
            dropout_p=self.attn_dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y)), ((k, v) if use_cache else None)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x, past=None, use_cache=False):
        a, kv = self.attn(self.ln1(x), past=past, use_cache=use_cache)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, kv


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # 重み共有: 入力の埋め込みと出力層で同じ行列を使う
        self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # 残差接続が深くなるほど出力が大きくなるのを抑える初期化
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, mean=0.0,
                                std=0.02 / (2 * cfg.n_layer) ** 0.5)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, past=None, pos_offset=0,
                use_cache=False):
        B, T = idx.shape
        assert pos_offset + T <= self.cfg.block_size, \
            f"文脈長 {pos_offset + T} > {self.cfg.block_size}"
        pos = torch.arange(pos_offset, pos_offset + T,
                           device=idx.device).unsqueeze(0)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))

        caches = [] if use_cache else None
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, past=None if past is None else past[i],
                        use_cache=use_cache)
            if use_cache:
                caches.append(kv)
        x = self.ln_f(x)

        if targets is None:
            # 生成時は最後の位置だけ計算すればよい
            logits = self.head(x[:, [-1], :])
            return (logits, caches) if use_cache else (logits, None)
        logits = self.head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                               targets.reshape(-1), ignore_index=0)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, top_p: float | None = None,
                 eos_id: int | None = None, logit_fn=None, callback=None):
        """
        1トークンずつ生成する.

        logit_fn(logits, generated_ids, step) -> logits
            生成の各ステップで確率を書き換えるフック。
            音楽理論による制約や盛り上がりの操作に使う。
        callback(token_id, step) -> bool
            生成したトークンを受け取る。True を返すとそこで打ち切る。
        """
        self.eval()
        block = self.cfg.block_size
        keep = block // 2          # 作り直すときに残す文脈の長さ
        past, pos = None, 0        # KVキャッシュと、その中のトークン数

        for step in range(max_new_tokens):
            if past is None or pos >= block:
                # 初回、または文脈が埋まったとき: 直近だけ残して作り直す。
                # 位置埋め込みが絶対位置なので、キャッシュをずらせないため。
                ctx = idx[:, -keep:]
                pos = ctx.shape[1]
                logits, past = self(ctx, pos_offset=0, use_cache=True)
            else:
                # 通常は直前の1トークンだけ計算すればよい
                logits, past = self(idx[:, -1:], past=past, pos_offset=pos,
                                    use_cache=True)
                pos += 1
            logits = logits[:, -1, :].float()

            if logit_fn is not None:
                logits = logit_fn(logits, idx, step)

            logits = logits / max(temperature, 1e-6)

            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < v[:, [-1]], -float("inf"))

            if top_p:
                srt, si = torch.sort(logits, descending=True, dim=-1)
                probs = F.softmax(srt, dim=-1).cumsum(dim=-1)
                remove = probs - F.softmax(srt, dim=-1) > top_p
                srt = srt.masked_fill(remove, -float("inf"))
                logits = torch.full_like(logits, -float("inf")).scatter(1, si, srt)

            # 全トークンが禁止された場合の保険。ここで .item() を呼ぶと
            # GPUとの同期が毎ステップ発生して非常に遅くなるため、
            # GPU上だけで判定して一様分布に戻す。
            all_blocked = torch.isinf(logits).all(dim=-1, keepdim=True)
            logits = torch.where(all_blocked, torch.zeros_like(logits), logits)

            probs = torch.nan_to_num(F.softmax(logits, dim=-1), nan=0.0)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)

            # 同期は1ステップにつき1回だけにまとめ、
            # 生成したトークンを必要な相手すべてに配る
            observer = getattr(logit_fn, "observe", None)
            if callback is not None or eos_id is not None or observer:
                nxt_id = int(nxt.item())
                if observer is not None:
                    observer(nxt_id)
                # callback が True を返したら打ち切る
                if callback is not None and callback(nxt_id, step):
                    break
                if eos_id is not None and nxt_id == eos_id:
                    break
        return idx
