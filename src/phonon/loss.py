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

def phonon_loss(model, voice, text_ids, latents):
    c, stop = model(voice, text_ids, latents)
    c = c[:,:-1].flatten(0, 1)
    latents = latents.flatten(0, 1)
    loss1, loss2 = lsd_loss(model.flow, latents, c)
    stoptargets = torch.zeros_like(stop)
    stoptargets[:, -1] = 1
    loss3 = F.binary_cross_entropy_with_logits(stop.flatten(0), stoptargets.flatten(0))
    return loss1, loss2, loss3
    