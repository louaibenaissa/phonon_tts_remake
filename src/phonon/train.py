import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .transformer import ModelConfig
from .model import PhononModel
from .loss import phonon_loss
from .dataset import LJDataset, collate


device = "cuda" if torch.cuda.is_available() else "cpu"

train_ds = LJDataset("data", "train")
train_loader = DataLoader(train_ds, batch_size=64,shuffle=True, collate_fn=collate)

val_ds = LJDataset("data", 'val')
val_loader = DataLoader(val_ds, batch_size=64,shuffle=True, collate_fn=collate)

config = ModelConfig(dropout=0.1, vocab_size=train_ds.sp.get_piece_size())
model = PhononModel(config)
model = model.to(device)
@torch.no_grad()
def validate(model, val_loader):
    l1, l2, l3 = 0, 0, 0
    for text_ids, latents in tqdm(val_loader):
        model.eval()
        text_ids = [t.to(device) for t in text_ids]
        latents = [lat.to(device) for lat in latents]

        cs, stops = model(text_ids, latents)
        a, b, c = phonon_loss(model.flow, cs, stops, latents)
        l1 += a.item()
        l2 += b.item()
        l3 += c.item()
    l1, l2, l3 = l1/len(val_loader), l2/len(val_loader), l3/len(val_loader)
    model.train()
    return l1, l2, l3
    
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
epochs = 80
best = float("+inf")
for epoch in tqdm(range(1, epochs+1)):
    step = 1
    for text_ids, latents in tqdm(train_loader):
    
        text_ids = [t.to(device) for t in text_ids]
        latents = [lat.to(device) for lat in latents]
        noisy = []
        for lat in latents:
            k  = torch.rand(len(lat), 1, device=device)
            noisy.append((1-k).sqrt()* lat + k.sqrt() * torch.randn_like(lat))
        texts = [t[-1:] if torch.rand(1).item() < 0.15 else t for t in text_ids]

        cs, stops = model(texts, noisy)
        
        l1, l2, l3 = phonon_loss(model.flow, cs, stops, latents)
        loss = l1 + l2 + 0.1*l3
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        
        if step % 100 == 0:
            tqdm.write(f"TRAINING : step : {step} | loss 1 : {l1} | loss 2 : {l2} | loss 3 : {l3}")
        step +=1 


    l1, l2, l3 = validate(model, val_loader)
    val = l1+l2
    if val<best: 
        best = val 
        torch.save(model.state_dict(), "data/phonon.pt")
    torch.save(model.state_dict(), "data/phonon_last.pt")
    tqdm.write(f"VALIDATION : Epoch {epoch} | loss 1 : {l1} | loss 2 : {l2} | loss 3 : {l3}")