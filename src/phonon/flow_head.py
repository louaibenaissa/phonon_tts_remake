import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

class LayerNorm(nn.LayerNorm):
    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        x = (x - mean) * torch.rsqrt(var + self.eps)
        if self.elementwise_affine:
            x = x * self.weight + self.bias
        return x


class FlowBlock(nn.Module):
    def __init__(self, dim: int = 512):
        super().__init__()
        self.dim = dim
        self.lin = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3*dim))
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.norm = LayerNorm(dim, eps=1e-6)
    def forward(self, h, cond):
        ssg = self.lin(cond)
        shift, scale, gate = ssg.split(self.dim, dim=-1)
        m = self.norm(h) * (1+scale) + shift 
        return h + gate * self.out(m)

class TimeEmbedding(nn.Module):
    def __init__(self, wavedim: int = 256, dim: int = 512, base: float = 10000.0):
        super().__init__()
        self.register_buffer('freqs', base ** (-2*torch.arange(wavedim//2)/wavedim), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(wavedim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.rms = nn.RMSNorm(dim, 1e-5)

    def forward(self, t):
        angles = t * self.freqs
        waves = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        return self.rms(self.mlp(waves))

class FinalLayer(nn.Module):
    def __init__(self, dim: int = 512, out_dim : int = 32):
        super().__init__()
        self.dim = dim
        self.lin = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2*dim))
        self.norm = LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.out = nn.Linear(dim, out_dim)

    def forward(self, h, cond):
        shift, scale = self.lin(cond).split(self.dim, dim=-1)
        m = self.norm(h)*(1+scale) + shift
        return self.out(m)

class FlowHead(nn.Module):
    def __init__(self, vec_dim: int = 32, dim: int = 512, base: float = 10000.0, n_layers = 6):
        super().__init__()
        self.xproj = nn.Linear(vec_dim, dim)
        self.latentproj = nn.Linear(dim, dim)
        self.s_embedding = TimeEmbedding(dim//2, dim, base)
        self.t_embedding = TimeEmbedding(dim//2, dim, base)
        self.blocks = nn.ModuleList([FlowBlock(dim) for _ in range(n_layers)])
        self.final = FinalLayer(dim, vec_dim)

    def forward(self, x, s, t, c):
        h = self.xproj(x)
        cond = self.latentproj(c) + 1/2*(self.t_embedding(t) + self.s_embedding(s))
        for block in self.blocks:
            h = block(h, cond)
        return self.final(h, cond)

# model = FlowHead()
# print(f"parameter count is : {sum(p.numel() for p in model.parameters())}")
