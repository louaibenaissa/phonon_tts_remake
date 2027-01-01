import math

import torch
import torch.nn as nn 
import torch.nn.functional as F

from .flow_head import FlowHead

loss = nn.MSELoss()

def lsd_loss(flow:FlowHead, x1, c):
    N, _ = x1.shape
    x0 = torch.randn_like(x1)
    a, b = torch.rand(N, 1, device=x1.device), torch.rand(N, 1, device=x1.device)
    s, t = torch.minimum(a,b), torch.maximum(a, b)
    xs, xt = x0 + s*(x1-x0), x0 + t*(x1-x0)
    loss1 = loss(flow(xt, t, t, c), x1-x0)
    
    def landing(t):
        return xs + (t-s) * flow(xs, s, t, c)

    Xt, dXt = torch.func.jvp(landing, (t,), (torch.ones_like(t),))

    with torch.no_grad():
        teacher = flow(Xt, t, t, c)

    loss2 = loss(dXt, teacher)
    return loss1, loss2

def phonon_loss(flow, cs, stops, latents):
    lengths = torch.tensor([len(lat) + 1 for lat in latents], device=stops.device)
    last = torch.zeros(len(stops), dtype=torch.bool, device=stops.device)
    last[lengths.cumsum(0) - 1] = True

    x1 = torch.cat(latents)                       # (N_frames, 32)
    loss1, loss2 = lsd_loss(flow, x1, cs[~last])
    loss3 = F.binary_cross_entropy_with_logits(stops, last.float())
    return loss1, loss2, loss3
    