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
    def __init__(self, d, nheads, dropout=0.1, base=10000, max_len = 1024):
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

