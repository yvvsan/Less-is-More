# -*- coding: utf-8 -*-
"""验证 Wan2.1-T2V-1.3B-Diffusers 模型下载完整且与 diffusers 兼容。
逐组件加载 + 最小前向，测完即释放内存。"""
import gc
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = os.environ.get("LISM_MODEL_DIR", str(ROOT / "models" / "Wan2.1-T2V-1.3B-Diffusers"))


def sep(t):
    print(f"\n===== {t} =====")


def main():
    t0 = time.time()
    sep("1/3 文本编码器 UMT5-XXL（最大，22GB）")
    from transformers import AutoTokenizer, UMT5EncoderModel

    tok = AutoTokenizer.from_pretrained(os.path.join(MODEL_DIR, "tokenizer"))
    te = UMT5EncoderModel.from_pretrained(
        os.path.join(MODEL_DIR, "text_encoder"),
        torch_dtype=torch.float32,
    ).eval()
    ids = tok(
        ["a cat sitting on a table"], padding="max_length",
        max_length=512, truncation=True, return_tensors="pt",
    )
    with torch.no_grad():
        emb = te(input_ids=ids["input_ids"], attention_mask=ids["attention_mask"]).last_hidden_state
    print(f"text_encoder OK  输出 shape={tuple(emb.shape)}  (期望 (1,512,4096))")
    del te, emb, ids, tok
    gc.collect()

    sep("2/3 生成器 WanTransformer3DModel（5.3GB）")
    from diffusers import WanTransformer3DModel

    tr = WanTransformer3DModel.from_pretrained(
        os.path.join(MODEL_DIR, "transformer"), torch_dtype=torch.float32,
    ).eval()
    print(f"transformer OK  num_layers={tr.config.num_layers} heads={tr.config.num_attention_heads} "
          f"head_dim={tr.config.attention_head_dim} text_dim={tr.config.text_dim}")
    n = sum(p.numel() for p in tr.parameters()) / 1e9
    print(f"transformer 参数量 = {n:.2f} B")
    del tr
    gc.collect()

    sep("3/3 VAE AutoencoderKLWan（0.5GB）")
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_pretrained(
        os.path.join(MODEL_DIR, "vae"), torch_dtype=torch.float32,
    ).eval()
    print(f"vae OK  z_dim={vae.config.z_dim} dim_mult={vae.config.dim_mult}")
    del vae
    gc.collect()

    print(f"\n全部组件加载成功，耗时 {time.time()-t0:.1f}s —— 模型下载完整且兼容 ✅")


if __name__ == "__main__":
    main()
