"""条件 cross-attention adapter（论文《Less is More》核心组件）。

结构：
  ConditionMLP:  标量 c∈[-1,1] -> num_tokens 个 embed_dim 维条件 token
  ConditionCrossAttn: 与文本 cross-attention 并行的额外 cross-attention，
     query 来自视频 latent，key/value 来自条件 token，输出乘以固定 gate 后
     加到文本 attention 的输出上： y = y_text + gate * y_cond

注入方式：只注入到 transformer 最深 1/3 的 block（论文的 deepest_third）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusers.models.transformers.transformer_wan import WanTransformerBlock, WanTransformer3DModel

_PATCHED = False


# --------------------------------------------------------------------------- #
# 组件
# --------------------------------------------------------------------------- #
class ConditionMLP(nn.Module):
    """标量 -> 条件 token 序列。共享于所有被注入的 block。"""

    def __init__(self, embed_dim: int = 256, num_tokens: int = 4, hidden: int = 256):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_tokens = num_tokens
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, embed_dim * num_tokens),
        )

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        # c: (B,) -> (B, num_tokens, embed_dim)
        x = self.mlp(c.float().unsqueeze(-1))
        return x.view(c.shape[0], self.num_tokens, self.embed_dim)


class ConditionCrossAttn(nn.Module):
    """与文本 attention 并行的条件 cross-attention（每个被注入 block 一份）。"""

    def __init__(self, dim: int, heads: int, head_dim: int, cond_dim: int = 256, num_tokens: int = 4):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.num_tokens = num_tokens
        inner = heads * head_dim
        self.to_q = nn.Linear(dim, inner, bias=True)
        self.to_k = nn.Linear(cond_dim, inner, bias=True)
        self.to_v = nn.Linear(cond_dim, inner, bias=True)
        self.to_out = nn.Linear(inner, dim, bias=True)
        nn.init.zeros_(self.to_out.weight)
        nn.init.zeros_(self.to_out.bias)
        self.norm_q = nn.RMSNorm(inner, eps=1e-6)
        self.norm_k = nn.RMSNorm(inner, eps=1e-6)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (B, N, dim)  cond: (B, num_tokens, cond_dim)
        q = self.norm_q(self.to_q(x))
        k = self.norm_k(self.to_k(cond))
        v = self.to_v(cond)
        q = q.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        k = k.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        v = v.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).flatten(2)
        return self.to_out(out)


# --------------------------------------------------------------------------- #
# 前向打补丁：让 block 接收 e_cond，让 transformer 计算并下发 e_cond
# --------------------------------------------------------------------------- #
def _patched_block_forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb, e_cond=None):
    if temb.ndim == 4:
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
            self.scale_shift_table.unsqueeze(0) + temb.float()
        ).chunk(6, dim=2)
        shift_msa, scale_msa, gate_msa = shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2)
        c_shift_msa, c_scale_msa, c_gate_msa = c_shift_msa.squeeze(2), c_scale_msa.squeeze(2), c_gate_msa.squeeze(2)
    else:
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
            self.scale_shift_table + temb.float()
        ).chunk(6, dim=1)

    # 1. self-attention
    norm_hidden_states = (self.norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa).type_as(hidden_states)
    attn_output = self.attn1(norm_hidden_states, None, None, rotary_emb)
    hidden_states = (hidden_states.float() + attn_output * gate_msa).type_as(hidden_states)

    # 2. cross-attention (text) + 并行的条件 cross-attention
    norm_hidden_states = self.norm2(hidden_states.float()).type_as(hidden_states)
    attn_output = self.attn2(norm_hidden_states, encoder_hidden_states, None, None)

    adapter = getattr(self, "cond_adapter", None)
    if adapter is not None and e_cond is not None:
        cond_output = adapter(norm_hidden_states, e_cond) * self.cond_gate
        hidden_states = hidden_states + attn_output + cond_output
    else:
        hidden_states = hidden_states + attn_output

    # 3. feed-forward
    norm_hidden_states = (self.norm3(hidden_states.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(hidden_states)
    ff_output = self.ffn(norm_hidden_states)
    hidden_states = (hidden_states.float() + ff_output.float() * c_gate_msa).type_as(hidden_states)

    return hidden_states


def _patched_transformer_forward(
    self,
    hidden_states,
    timestep,
    encoder_hidden_states,
    encoder_hidden_states_image=None,
    return_dict=True,
    attention_kwargs=None,
):
    batch_size, num_channels, num_frames, height, width = hidden_states.shape
    p_t, p_h, p_w = self.config.patch_size
    post_patch_num_frames = num_frames // p_t
    post_patch_height = height // p_h
    post_patch_width = width // p_w

    rotary_emb = self.rope(hidden_states)

    hidden_states = self.patch_embedding(hidden_states)
    hidden_states = hidden_states.flatten(2).transpose(1, 2)
    hidden_states = hidden_states.contiguous()

    if timestep.ndim == 2:
        ts_seq_len = timestep.shape[1]
        timestep = timestep.flatten()
    else:
        ts_seq_len = None

    temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = self.condition_embedder(
        timestep, encoder_hidden_states, encoder_hidden_states_image, timestep_seq_len=ts_seq_len
    )
    if ts_seq_len is not None:
        timestep_proj = timestep_proj.unflatten(2, (6, -1))
    else:
        timestep_proj = timestep_proj.unflatten(1, (6, -1))

    if encoder_hidden_states_image is not None:
        encoder_hidden_states = torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)

    # ---- 条件 embedding：从 attention_kwargs 取标量 c ----
    attention_kwargs = attention_kwargs or {}
    c = attention_kwargs.get("cond_scalar", None)
    e_cond = None
    if getattr(self, "cond_mlp", None) is not None and c is not None:
        c = torch.as_tensor(c, device=hidden_states.device, dtype=torch.float32)
        e_cond = self.cond_mlp(c).to(hidden_states.dtype)

    # ---- transformer blocks ----
    if torch.is_grad_enabled() and self.gradient_checkpointing:
        for block in self.blocks:
            hidden_states = self._gradient_checkpointing_func(
                block, hidden_states, encoder_hidden_states, timestep_proj, rotary_emb, e_cond
            )
    else:
        for block in self.blocks:
            hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb, e_cond)

    # ---- output ----
    if temb.ndim == 3:
        shift, scale = (self.scale_shift_table.unsqueeze(0).to(temb.device) + temb.unsqueeze(2)).chunk(2, dim=2)
        shift, scale = shift.squeeze(2), scale.squeeze(2)
    else:
        shift, scale = (self.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(2, dim=1)

    shift = shift.to(hidden_states.device)
    scale = scale.to(hidden_states.device)

    hidden_states = (self.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
    hidden_states = self.proj_out(hidden_states)

    hidden_states = hidden_states.reshape(
        batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
    )
    hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
    output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    if not return_dict:
        return (output,)

    from diffusers.models.modeling_outputs import Transformer2DModelOutput

    return Transformer2DModelOutput(sample=output)


def _ensure_patched():
    global _PATCHED
    if _PATCHED:
        return
    WanTransformerBlock.forward = _patched_block_forward
    WanTransformer3DModel.forward = _patched_transformer_forward
    _PATCHED = True


# --------------------------------------------------------------------------- #
# 注入 / 保存 / 加载
# --------------------------------------------------------------------------- #
def graft_condition_adapters(
    transformer: WanTransformer3DModel,
    cond_dim: int = 256,
    num_tokens: int = 4,
    gate: float = 0.5,
    blocks: str = "deepest_third",
) -> ConditionMLP:
    """把条件 adapter 注入到 transformer 的最深 1/3 block。返回共享的 ConditionMLP。"""
    _ensure_patched()

    num = len(transformer.blocks)
    start = num * 2 // 3 if blocks == "deepest_third" else 0
    ids = list(range(start, num))

    cfg = transformer.config
    dim = cfg.num_attention_heads * cfg.attention_head_dim
    heads = cfg.num_attention_heads
    head_dim = cfg.attention_head_dim

    mlp = ConditionMLP(cond_dim, num_tokens).to(dtype=torch.float32)
    for i in ids:
        blk = transformer.blocks[i]
        blk.cond_adapter = ConditionCrossAttn(dim, heads, head_dim, cond_dim, num_tokens).to(dtype=torch.float32)
        blk.cond_gate = gate

    transformer.cond_mlp = mlp
    transformer.cond_blocks = ids
    return mlp


def condition_state_dict(transformer: WanTransformer3DModel) -> dict:
    """收集所有条件 adapter 的参数（用于保存 checkpoint）。"""
    state = {}
    if getattr(transformer, "cond_mlp", None) is None:
        return state
    state["cond_mlp"] = transformer.cond_mlp.state_dict()
    state["cond_blocks"] = transformer.cond_blocks
    for i in transformer.cond_blocks:
        state[f"cond_adapter.{i}"] = transformer.blocks[i].cond_adapter.state_dict()
    return state


def load_condition_state(transformer: WanTransformer3DModel, state: dict, cond_dim: int = 256, num_tokens: int = 4, gate: float = 0.5):
    """恢复条件 adapter 参数（若尚未注入则先注入）。"""
    if "cond_mlp" not in state:
        raise ValueError("checkpoint 中不含 cond_mlp")
    if getattr(transformer, "cond_mlp", None) is None:
        graft_condition_adapters(transformer, cond_dim, num_tokens, gate)
    transformer.cond_mlp.load_state_dict(state["cond_mlp"])
    for i in transformer.cond_blocks:
        transformer.blocks[i].cond_adapter.load_state_dict(state[f"cond_adapter.{i}"])
