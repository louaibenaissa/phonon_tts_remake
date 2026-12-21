import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


class FlowBlock(nn.Module):
    def __init__(self, dim: int = 512):
        super().__init__()
        self.dim = dim
        self.lin = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3*dim))
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
    def forward(self, h, cond):
        ssg = self.lin(cond)
        shift, scale, gate = ssg.split(self.dim, dim=-1)
        m = self.norm(h) * (1+scale) + shift 
        return h + gate * self.out(m)

class TimeEmbedding(nn.Module):
    def __init__(self, wavedim: int = 256, dim: int = 512, base: float = 10000.0):
        super().__init__()
        self.freqs = base ** (-2*torch.arange(wavedim//2)/wavedim)
        self.mlp = nn.Sequential(nn.Linear(wavedim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.rms = nn.RMSNorm(dim, 1e-5)

    def forward(self, t):
        angles = t * self.freqs
        waves = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        return self.rms(self.mlp(waves))

