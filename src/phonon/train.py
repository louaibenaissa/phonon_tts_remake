import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import ModelConfig
from .phonon import PhononModel
from .loss import phonon_loss
device = "cuda" if torch.cuda.is_available() else "cpu"

config = ModelConfig(dropout=0.0)
model = PhononModel(config)
model = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)


