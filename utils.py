"""共享工具：文本编码、VAE 编解码、组件加载、视频保存。"""
import re
from pathlib import Path

import numpy as np
import torch

from config import MODEL_DIR

DTYPE = torch.bfloat16


def prompt_clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# --------------------------------------------------------------------------- #
# 组件加载
# --------------------------------------------------------------------------- #
def load_transformer(dtype=DTYPE):
    from diffusers.models.transformers.transformer_wan import WanTransformer3DModel

    return WanTransformer3DModel.from_pretrained(MODEL_DIR / "transformer", torch_dtype=dtype)


def load_vae(dtype=DTYPE):
    from diffusers import AutoencoderKLWan

    return AutoencoderKLWan.from_pretrained(MODEL_DIR / "vae", torch_dtype=dtype)


def load_text_encoder(dtype=DTYPE):
    from transformers import AutoTokenizer, UMT5EncoderModel

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR / "tokenizer")
    encoder = UMT5EncoderModel.from_pretrained(MODEL_DIR / "text_encoder", torch_dtype=dtype)
    return tokenizer, encoder


def load_scheduler():
    from diffusers import UniPCMultistepScheduler

    return UniPCMultistepScheduler.from_pretrained(MODEL_DIR / "scheduler")


def apply_flow_shift(sigma: torch.Tensor, shift: float = None) -> torch.Tensor:
    """Wan flow-matching 时间平移: σ -> shift·σ / (1 + (shift-1)·σ)。"""
    from config import FLOW_SHIFT

    shift = FLOW_SHIFT if shift is None else shift
    return shift * sigma / (1 + (shift - 1) * sigma)


# --------------------------------------------------------------------------- #
# 文本编码（复刻 WanPipeline._get_t5_prompt_embeds 的语义）
# --------------------------------------------------------------------------- #
@torch.no_grad()
def encode_text(tokenizer, text_encoder, prompts, max_sequence_length=512, device="cuda", dtype=DTYPE):
    if isinstance(prompts, str):
        prompts = [prompts]
    prompts = [prompt_clean(u) for u in prompts]
    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
    seq_lens = mask.gt(0).sum(dim=1).long()

    emb = text_encoder(input_ids.to(device), mask.to(device)).last_hidden_state
    emb = emb.to(dtype=dtype, device=device)

    trimmed = [u[:v] for u, v in zip(emb, seq_lens)]
    emb = torch.stack(
        [torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))]) for u in trimmed], dim=0
    )
    return emb  # (B, max_seq, text_dim)


# --------------------------------------------------------------------------- #
# VAE 编解码（含 Wan 的 latents_mean / latents_std 归一化）
# --------------------------------------------------------------------------- #
def _mean_std(vae, device, dtype):
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=dtype).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device, dtype=dtype).view(1, -1, 1, 1, 1)
    return mean, std


@torch.no_grad()
def encode_video_latents(vae, video, device="cuda"):
    """video: (B, 3, T, H, W) in [-1, 1] -> 归一化 latent (B, 16, T/4, H/8, W/8)。"""
    video = video.to(device=device, dtype=vae.dtype)
    raw = vae.encode(video).latent_dist.mode()
    mean, std = _mean_std(vae, device, raw.dtype)
    return (raw - mean) / std


@torch.no_grad()
def decode_latents(vae, latents):
    """归一化 latent -> video (B, 3, T, H, W) in [-1, 1]。"""
    mean, std = _mean_std(vae, latents.device, latents.dtype)
    raw = latents * std + mean
    return vae.decode(raw).sample


# --------------------------------------------------------------------------- #
# 视频 IO
# --------------------------------------------------------------------------- #
def save_video(frames, path: Path, fps: int = 16):
    """frames: (T, H, W, 3)，float[0,1] 或 uint8。"""
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(frames)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    imageio.mimsave(path, [arr[i] for i in range(len(arr))], fps=fps)
    return path


def frames_to_video_tensor(frames_uint8):
    """(T,H,W,3) uint8 -> (1,3,T,H,W) float [-1,1]。"""
    vid = torch.from_numpy(np.asarray(frames_uint8)).float()
    vid = vid / 127.5 - 1.0
    return vid.permute(3, 0, 1, 2).unsqueeze(0).contiguous()


def video_tensor_to_frames(video):
    """(1,3,T,H,W) float [-1,1] -> (T,H,W,3) float [0,1]。"""
    v = video[0].permute(1, 2, 3, 0).float().cpu().numpy()
    v = (v + 1.0) / 2.0
    return np.clip(v, 0, 1)
