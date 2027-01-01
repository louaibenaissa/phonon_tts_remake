import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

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

        self.bos = nn.Parameter(torch.zeros(1, 32))

    def forward(self, text_ids, latents, voices=None):
        if voices is None :
            voices = [None] * len(text_ids)
        seqs = []
        for text, lat, voice in zip(text_ids, latents, voices):
            text = self.embedding(text)
            lat = self.latlin(torch.cat([self.bos, lat]))
            input = torch.cat([text, lat])
            if voice is not None:
                voice = self.reflin(voice)
                input = torch.cat([voice, input])
            seqs.append(input)          
        x = pad_sequence(seqs, batch_first=True)
        out = self.transformer(x)
        cs = []
        stops = []
        for i in range(len(seqs)):
            end = len(seqs[i])
            f = len(latents[i]) + 1
            c = out[i, end-f:end]
            stops.append(self.stop_head(c))
            cs.append(c)
        cs = torch.cat(cs)
        stops = torch.cat(stops).squeeze(-1)
        return cs, stops
    
    @torch.no_grad()
    def generate(self, text_ids, max_frames, threshold, voice=None):
        latents = torch.empty(0, 32, device=text_ids.device)
        while len(latents) < max_frames:
            c, stop = self([text_ids], [latents], [voice])
            if stop[-1] > threshold :
                break
            x = torch.randn([1, 32], device=text_ids.device)
            vel = self.flow(x, 0, 1, c[-1:])
            latents = torch.cat([latents, x + vel])
        return latents