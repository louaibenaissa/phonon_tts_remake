import json


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from safetensors.torch import load_file, save_file
from phonon.prepare_data import load_codec, read_file, add_split, encode_all
import sentencepiece as spm 


class LJDataset(Dataset):
    def __init__(self, path, split):
        super().__init__()
        with open(f"{path}/metadata.json", encoding="utf-8") as f:
            rows = json.load(f)
        latents = load_file(f"{path}/latents.safetensors")["latents"]
        stats = load_file(f"{path}/stats.safetensors")
        mean, std = stats["mean"], stats["std"]
        self.latents = (latents - mean) / std
        self.rows = [row for row in rows if row["split"]==split]
        self.sp = spm.SentencePieceProcessor(model_file=f"{path}/tokenizer.model")
    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        text_ids = torch.tensor(self.sp.encode(row["text"]) + [2])
        latents = self.latents[row["start"]:row["start"]+row["n_frames"]]
        return text_ids, latents

def collate(batch):
    texts, latents = zip(*batch)
    return texts, latents



if __name__ == "__main__":
    ds = LJDataset("data", "train")
    loader = DataLoader(ds, batch_size=64,shuffle=True, collate_fn=collate)
    texts, latents = next(iter(loader))
    print(len(texts), len(latents))
    print(texts[0].shape, latents[0].shape)