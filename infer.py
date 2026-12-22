"""推理：加载训练好的 LoRA + 条件 adapter，按条件标量 c 生成可控视频。

用法示例：
  python infer.py --control shutter --epoch 300 --condition -1.0 0.0 1.0 \
      --prompt "a red car moving left to right on a road" --frames 33 --size 320x512
"""
import argparse
import re
from pathlib import Path

import torch

from config import CHECKPOINT_DIR, OUTPUT_DIR
import conditioning
import utils

NEG_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，"
    "畸形的，毁容的，形态畸形的肢体，手指融合，静态不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def load_controlled_model(control: str, epoch: int, decoupled: bool = False):
    """加载 LoRA + 条件 adapter，返回 (peft_model, base_model)。"""
    ckpt_dir = CHECKPOINT_DIR / control / f"epoch_{epoch}"
    cond_ckpt = torch.load(ckpt_dir / "conditioning.pt", map_location="cpu", weights_only=True)
    meta = cond_ckpt["meta"]

    transformer = utils.load_transformer(torch.bfloat16)
    transformer.requires_grad_(False)

    from peft import PeftModel

    peft = PeftModel.from_pretrained(transformer, ckpt_dir)
    base = peft.get_base_model()

    conditioning.graft_condition_adapters(
        base, cond_dim=meta["cond_dim"], num_tokens=meta["num_tokens"], gate=meta["gate"]
    )
    conditioning.load_condition_state(
        base, cond_ckpt["cond_state"], meta["cond_dim"], meta["num_tokens"], meta["gate"]
    )

    # Decoupled（论文推理策略）：丢弃浅层 2/3 块的 LoRA，仅保留最深 1/3（+ adapter）。
    if decoupled:
        num = len(base.blocks)
        start = num * 2 // 3
        for name, p in base.named_parameters():
            m = re.match(r"blocks\.(\d+)\.", name)
            if m and int(m.group(1)) < start and "lora_B" in name:
                p.data.zero_()
        print(f"[decoupled] 已丢弃前 {start}/{num} 块的 LoRA", flush=True)

    peft.eval()
    return peft, base


@torch.no_grad()
def generate(base, prompt, c, *, seed, height, width, num_frames, num_steps, guidance, negative_prompt):
    device = "cuda"
    # 1) 文本编码（T5 用后立即卸载，释放显存）
    tokenizer, t5 = utils.load_text_encoder()
    t5.to(device)
    pos = utils.encode_text(tokenizer, t5, [prompt], device=device)
    neg = utils.encode_text(tokenizer, t5, [negative_prompt], device=device)
    t5.to("cpu")
    del t5, tokenizer
    torch.cuda.empty_cache()

    # 2) scheduler（UniPC, flow_shift=3.0）
    scheduler = utils.load_scheduler()
    scheduler.set_timesteps(num_steps, device=device)
    scheduler.set_begin_index(0)
    timesteps = scheduler.timesteps

    # 3) 初始 latent（flow matching: 纯噪声）
    latent_frames = (num_frames - 1) // 4 + 1
    shape = (1, 16, latent_frames, height // 8, width // 8)
    g = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn(shape, generator=g, device=device, dtype=torch.float32)
    latents = latents * scheduler.init_noise_sigma

    # 4) 去噪循环（CFG）
    base.to(device)
    cond = {"cond_scalar": [float(c)]}
    for i, t in enumerate(timesteps):
        tb = t.expand(1)
        lm = latents.to(torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pos_pred = base(
                hidden_states=lm, timestep=tb, encoder_hidden_states=pos,
                attention_kwargs=cond, return_dict=False,
            )[0]
            neg_pred = base(
                hidden_states=lm, timestep=tb, encoder_hidden_states=neg,
                attention_kwargs=cond, return_dict=False,
            )[0]
        noise_pred = neg_pred.float() + guidance * (pos_pred.float() - neg_pred.float())
        latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
        if (i + 1) % 10 == 0 or i == len(timesteps) - 1:
            print(f"  [condition c={c:+.2f}] denoise {i+1}/{len(timesteps)}", flush=True)

    # 5) 解码（transformer 卸载，VAE 上卡）
    base.to("cpu")
    torch.cuda.empty_cache()
    vae = utils.load_vae().to(device)
    video = utils.decode_latents(vae, latents.to(vae.dtype))
    frames = utils.video_tensor_to_frames(video)
    del vae
    torch.cuda.empty_cache()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True, choices=["shutter", "aperture"])
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--condition", type=float, nargs="+", default=[-1.0, 0.0, 1.0])
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative_prompt", default=NEG_PROMPT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--size", default="320x512", help="height x width，如 320x512")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--decoupled", action="store_true")
    args = ap.parse_args()

    height, width = (int(x) for x in args.size.lower().split("x"))
    assert (args.frames - 1) % 4 == 0, "帧数需满足 (frames-1) % 4 == 0"

    _, base = load_controlled_model(args.control, args.epoch, decoupled=args.decoupled)

    out_dir = OUTPUT_DIR / args.control / f"epoch_{args.epoch}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for c in args.condition:
        frames = generate(
            base, args.prompt, c,
            seed=args.seed, height=height, width=width, num_frames=args.frames,
            num_steps=args.steps, guidance=args.guidance, negative_prompt=args.negative_prompt,
        )
        out = out_dir / f"c{c:+.2f}_seed{args.seed}.mp4"
        utils.save_video(frames, out)
        print(f"已保存 -> {out}", flush=True)


if __name__ == "__main__":
    main()
