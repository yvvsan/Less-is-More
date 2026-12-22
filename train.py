"""LoRA（骨干）+ 条件 cross-attention adapter 联合训练（论文《Less is More》方法）。

流程：冻结骨干 → peft LoRA(rank=32, 全骨干线性层) → 注入条件 adapter 到最深 1/3 块
      → 只训练 LoRA + 条件 adapter。流匹配(flow matching)目标：速度 v = ε - x0。
"""
import argparse
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from config import DATA_DIR, CHECKPOINT_DIR
import conditioning
import utils


def sample_logit_normal(shape, device):
    return torch.sigmoid(torch.randn(shape, device=device))


class LatentDataset(Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = torch.load(self.files[i], map_location="cpu", weights_only=True)
        # 去掉 batch 维，交给 DataLoader 的默认 collate 拼 batch：
        #   latent (1,16,f,h,w) -> (16,f,h,w) -> collate -> (1,16,f,h,w)
        #   text_emb (512,4096) -> collate -> (1,512,4096)
        return d["latent"][0], d["text_emb"], float(d["c"])


@torch.no_grad()
def evaluate(model, dl, device, max_batches=16):
    model.eval()
    total, n = 0.0, 0
    for latent, text_emb, c in dl:
        latent = latent.to(device, torch.bfloat16)
        text_emb = text_emb.to(device, torch.bfloat16)
        c = c.to(device, dtype=torch.float32)
        sigma = sample_logit_normal((1,), device)
        sigma = utils.apply_flow_shift(sigma)
        noise = torch.randn_like(latent)
        sigma_b = sigma.view(1, 1, 1, 1, 1).to(torch.bfloat16)
        xt = ((1 - sigma_b) * latent + sigma_b * noise).to(torch.bfloat16)
        t = sigma * 1000.0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(
                hidden_states=xt,
                timestep=t,
                encoder_hidden_states=text_emb,
                attention_kwargs={"cond_scalar": c.tolist()},
                return_dict=False,
            )[0]
            loss = F.mse_loss(pred.float(), (noise - latent).float())
        total += loss.item()
        n += 1
        if n >= max_batches:
            break
    model.train()
    return total / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True, choices=["shutter", "aperture"])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--cond_dim", type=int, default=256)
    ap.add_argument("--num_tokens", type=int, default=4)
    ap.add_argument("--gate", type=float, default=0.5)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- 模型：冻结骨干 + LoRA ----
    transformer = utils.load_transformer(torch.bfloat16)
    transformer.requires_grad_(False)
    transformer.enable_gradient_checkpointing()

    from peft import LoraConfig, get_peft_model

    linear_names = [
        n
        for n, m in transformer.named_modules()
        if isinstance(m, torch.nn.Linear) and n.startswith("blocks.")
    ]
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,  # 有效 scale = alpha/rank = 1.0
        lora_dropout=0.0,
        target_modules=linear_names,
        bias="none",
    )
    peft_model = get_peft_model(transformer, lora_cfg)
    base = peft_model.get_base_model()

    # ---- 注入条件 adapter（LoRA 之后，避免被 LoRA 包裹） ----
    conditioning.graft_condition_adapters(
        base, cond_dim=args.cond_dim, num_tokens=args.num_tokens, gate=args.gate
    )

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    print(f"可训练参数: {n_params/1e6:.2f}M  (LoRA + 条件 adapter)", flush=True)

    # ---- 优化器：优先 8-bit AdamW，缺失时退回 torch AdamW ----
    try:
        import bitsandbytes as bnb

        opt = bnb.optim.AdamW8bit(trainable, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01, eps=1e-8)
        print("优化器: AdamW8bit (bitsandbytes)", flush=True)
    except Exception:
        opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01, eps=1e-8)
        print("优化器: torch.AdamW (bitsandbytes 不可用，已退回)", flush=True)

    # ---- 数据 ----
    files = sorted((DATA_DIR / args.control / "latents").glob("*.pt"))
    random.Random(args.seed).shuffle(files)
    split = max(1, int(len(files) * 0.9))
    train_ds = LatentDataset(files[:split])
    eval_ds = LatentDataset(files[split:])
    train_dl = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
    eval_dl = DataLoader(eval_ds, batch_size=1, shuffle=False, num_workers=0)
    print(f"数据: train={len(train_ds)} eval={len(eval_ds)}", flush=True)

    device = "cuda"
    peft_model.to(device)
    ckpt_dir = CHECKPOINT_DIR / args.control

    # ---- 训练 ----
    global_step = 0
    for epoch in range(args.epochs):
        peft_model.train()
        epoch_loss = 0.0
        t0 = time.time()
        for latent, text_emb, c in train_dl:
            latent = latent.to(device, torch.bfloat16)
            text_emb = text_emb.to(device, torch.bfloat16)
            c = c.to(device, dtype=torch.float32)

            sigma = sample_logit_normal((1,), device)
            sigma = utils.apply_flow_shift(sigma)  # Wan flow_shift=3.0，与推理 scheduler 一致
            noise = torch.randn_like(latent)
            sigma_b = sigma.view(1, 1, 1, 1, 1).to(torch.bfloat16)
            xt = ((1 - sigma_b) * latent + sigma_b * noise).to(torch.bfloat16)
            t = sigma * 1000.0
            target = (noise - latent).to(torch.bfloat16)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = base(
                    hidden_states=xt,
                    timestep=t,
                    encoder_hidden_states=text_emb,
                    attention_kwargs={"cond_scalar": c.tolist()},
                    return_dict=False,
                )[0]
                loss = F.mse_loss(pred.float(), target.float()) / args.grad_accum

            loss.backward()

            if (global_step + 1) % args.grad_accum == 0:
                if global_step < args.warmup_steps:
                    lr = args.lr * (global_step + 1) / args.warmup_steps
                    for g in opt.param_groups:
                        g["lr"] = lr
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

            epoch_loss += loss.item() * args.grad_accum
            global_step += 1

            if global_step % 50 == 0:
                print(
                    f"epoch {epoch} step {global_step} loss {loss.item()*args.grad_accum:.4f}",
                    flush=True,
                )

        # ---- eval ----
        eval_loss = evaluate(base, eval_dl, device)
        print(
            f"[epoch {epoch}] train_loss {epoch_loss/max(len(train_dl),1):.4f} "
            f"eval_loss {eval_loss:.4f}  ({time.time()-t0:.1f}s)",
            flush=True,
        )

        # ---- 保存 ----
        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            save_dir = ckpt_dir / f"epoch_{epoch + 1}"
            save_dir.mkdir(parents=True, exist_ok=True)
            peft_model.save_pretrained(save_dir)  # LoRA
            cond_state = conditioning.condition_state_dict(base)
            torch.save(
                {
                    "cond_state": cond_state,
                    "meta": {
                        "control": args.control,
                        "cond_dim": args.cond_dim,
                        "num_tokens": args.num_tokens,
                        "gate": args.gate,
                        "rank": args.rank,
                    },
                },
                save_dir / "conditioning.pt",
            )
            print(f"已保存 checkpoint -> {save_dir}", flush=True)

    print("训练完成。", flush=True)


if __name__ == "__main__":
    main()
