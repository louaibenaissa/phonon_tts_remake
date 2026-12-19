import torch
import torch.nn as nn
import torch.nn.functional as F

class MHA(nn.Module):
    def __init__(self, d, nheads, dropout=0.1):
        super().__init__()
        assert d%nheads==0, "invalid number of heads."
        self.dhead = d // nheads
        self.nheads = nheads
        self.dmodel = d
        self.dropout= nn.Dropout(dropout)
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x:torch.Tensor):
        B, N, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.dmodel, dim=-1)
        q, k, v = q.reshape(B, N, self.nheads, self.dhead).transpose(1, 2), k.reshape(B, N, self.nheads, self.dhead).transpose(1, 2), v.reshape(B, N, self.nheads, self.dhead).transpose(1, 2)
        output = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        return self.out(output.transpose(1,2).reshape(B, N, self.dmodel))
