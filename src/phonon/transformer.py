from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class RoPE(nn.Module):
    def __init__(self, d, base, max_len):
        super().__init__()
        freqs = base**(-2*torch.arange(d//2)/d)
        positions = torch.arange(max_len)
        angles = torch.outer(positions, freqs)
        angles = torch.cat([angles, angles], dim=-1)
        self.register_buffer('cos', torch.cos(angles), persistent=False)
        self.register_buffer('sin', torch.sin(angles), persistent=False)

    def rot_half(self, x): # B, nheads, N, dhead
        _, _, _, d = x.shape
        return torch.cat([-x[...,d//2:], x[...,:d//2]], dim=-1)
    
    def forward(self, q, offset):
        _, _, N, _ = q.shape
        return q*self.cos[offset:offset+N, :] + self.rot_half(q) * self.sin[offset:offset+N, :]


class MHA(nn.Module):
    def __init__(self, d, nheads, dropout=0.1, base=10000, max_len = 8192):
        super().__init__()
        assert d%nheads==0, "invalid number of heads."
        self.dhead = d // nheads
        self.nheads = nheads
        self.dmodel = d
        self.dropout= nn.Dropout(dropout)
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.rope = RoPE(self.dhead, base, max_len)

    def forward(self, x:torch.Tensor, offset: int = 0):
        B, N, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.dmodel, dim=-1)
        q, k, v = q.reshape(B, N, self.nheads, self.dhead).transpose(1, 2), k.reshape(B, N, self.nheads, self.dhead).transpose(1, 2), v.reshape(B, N, self.nheads, self.dhead).transpose(1, 2)
        q, k = self.rope(q, offset), self.rope(k, offset)
        output = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        return self.out(output.transpose(1,2).reshape(B, N, self.dmodel))


class Block(nn.Module):
    def __init__(self, d, nheads, dropout, base, max_len, hidden_dim):
        super().__init__()
        self.attn = MHA(d, nheads, dropout, base, max_len)
        self.mlp = nn.Sequential(nn.Linear(d, hidden_dim, bias=False), nn.GELU(), nn.Linear(hidden_dim, d, bias=False))
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
    def forward(self, x, offset):
        x = x + self.attn(self.norm1(x), offset)
        x = x + self.mlp(self.norm2(x))
        return x



@dataclass
class ModelConfig:
    dmodel : int = 512
    nheads : int = 8
    dropout : float = 0.1
    rope_base : float = 10000.0
    max_len : int = 8192
    nlayers : int = 6
    hidden_dim : int = 2048
    vocab_size : int = 4001

class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.blocks = nn.ModuleList([Block(cfg.dmodel, cfg.nheads, cfg.dropout, cfg.rope_base, cfg.max_len, cfg.hidden_dim) for _ in range(cfg.nlayers)])
        self.final_norm = nn.LayerNorm(cfg.dmodel)
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.dmodel, padding_idx=3)
        self.stop_head = nn.Linear(cfg.dmodel, 1)

    def forward(self, x, offset=0):
        for block in self.blocks: 
            x = block(x, offset)
        x = self.final_norm(x)
        return x, self.stop_head(x)

