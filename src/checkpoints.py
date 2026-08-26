"""
チェックポイントの読み込みと、モード(piano / gm)の取り違え防止.

ピアノ用とGM用では語彙がまったく違うため、取り違えると
エラーにならないまま意味のない曲が出てくる。読み込み時に必ず照合する。
"""
from __future__ import annotations

import os

import torch


def checkpoint_mode(ck: dict) -> str:
    """チェックポイントがどちらのモードか. 古いものは語彙サイズから推測する."""
    if "mode" in ck:
        return ck["mode"]
    from src.tokenizer import VOCAB_SIZE as PIANO_VOCAB
    from src.tokenizer_gm import VOCAB_SIZE as GM_VOCAB
    v = ck["cfg"]["vocab_size"]
    if v == GM_VOCAB:
        return "gm"
    if v == PIANO_VOCAB:
        return "piano"
    return "unknown"


def load_checkpoint(path: str, expect_mode: str, device: str = "cpu") -> dict:
    """チェックポイントを読み、期待するモードと違えば分かりやすく止める."""
    if not os.path.exists(path):
        raise SystemExit(
            f"[!] {path} がありません。\n"
            f"    学習するか、Releases から入手して checkpoints/ に置いてください。\n"
            f"    (piano用: model_piano.pt / GM用: model_gm.pt)")
    ck = torch.load(path, map_location=device)
    mode = checkpoint_mode(ck)
    if mode != expect_mode:
        other = "generate_gm.py" if mode == "gm" else "generate.py"
        raise SystemExit(
            f"[!] {path} は {mode} 用のモデルです "
            f"(語彙 {ck['cfg']['vocab_size']})。\n"
            f"    このスクリプトは {expect_mode} 用です。{other} を使うか、"
            f"--ckpt で {expect_mode} 用のモデルを指定してください。")
    return ck
