import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from phonon.transformer import Transformer, ModelConfig
from phonon.flow_head import FlowHead


class PhononModel(nn.Module):
    def __init__(self, cfg = ModelConfig()):
        super().__init__()
        self.transformer = Transformer(cfg)
        self.flow = FlowHead()

        self.latlin = nn.Linear(32, cfg.dmodel, bias=False)
        self.reflin = nn.Linear(cfg.dmodel, cfg.dmodel, bias=False)

        self.embedding = nn.Embedding(cfg.vocab_size, cfg.dmodel, padding_idx=3)
        self.stop_head = nn.Linear(cfg.dmodel, 1)

        self.bos = nn.Parameter(torch.zeros(1, 1, 32))

    def forward(self, voice, text_ids, latents):
        B, _, _ = latents.shape
        bos = self.bos.expand(B, -1, -1)
        latents = torch.cat([bos, latents], dim=1) # B, T, 32
        latproj = self.latlin(latents) # B, Tlat, 512
        voicproj = self.reflin(voice) # B, Tvoice, 512
        tex = self.embedding(text_ids) # B, lentex, 512
        input = torch.cat([voicproj, tex, latproj], dim=1)
        c = self.transformer(input)[:,-latents.shape[1]:,:]
        stop = self.stop_head(c)
        return c, stop
    
    @torch.no_grad()
    def generate(self, voice, text_ids, max_frames, threshold):
        latents = torch.empty(1, 0, 32)
        while latents.shape[1] < max_frames:
            c, stop = self(voice, text_ids, latents)
            if stop[:, -1, :] > threshold :
                break
            x = torch.randn([1, 32])
            vel = self.flow(x, 0, 1, c[:, -1, :])
            latents = torch.cat([latents, (x + vel).unsqueeze(1)], dim=1)
        return latents

if __name__ == "__main__":
    model = PhononModel()
    print(f"total is {sum([p.numel() for p in model.parameters()])}")
    voice = torch.randn(1, 20, 512)
    text_ids =  torch.randint(0, 4001, (1, 10))
    max_frames=10
    threshold=1e9
    model.eval()
    latents = model.generate(voice, text_ids, max_frames, threshold)
    print(f'latent shape : {latents.shape}')