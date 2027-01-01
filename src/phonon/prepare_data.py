import os
import random
import json

import soundfile
import scipy.signal as ssg
import torch 


from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from pocket_tts.models.mimi import build_mimi
from pocket_tts.utils.config import CONFIGS_DIR, load_config

from tqdm import tqdm

import sentencepiece as spm


def train_tokenizer(rows, vocab_size=1000):
    texts = [row["text"] for row in rows if row["split"] == "train"]
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(texts), model_prefix="data/tokenizer",
        vocab_size=vocab_size, model_type="unigram", character_coverage=1.0,
        max_sentencepiece_length=6, split_digits=True, byte_fallback=True,
        normalization_rule_name="identity", remove_extra_whitespaces=False,
        unk_id=0, bos_id=1, eos_id=2, pad_id=3, hard_vocab_limit=False)


def load_codec(device):
    cfg = load_config(CONFIGS_DIR / "english.yaml")
    path, revision = cfg.weights_path.removeprefix("hf://").split("@")
    owner, name, filename = path.split("/",2)
    weights = load_file(hf_hub_download(f"{owner}/{name}", filename, revision=revision))
    mimi = build_mimi(cfg.mimi)
    mimi.load_state_dict({k.removeprefix("mimi."):v for k, v in weights.items() if k.startswith("mimi.")})
    return mimi.to(device).eval().requires_grad_(False)

def read_file(root):
    out = []
    csv_path = f"{root}/metadata.csv"
    with open(csv_path, encoding="utf-8") as f:
        for line in f:
            id, _, text = line.strip().split("|")
            out.append({"id":id, "text":text, "path":f"{root}/wavs/{id}.wav"})
    return out

def load_audio(path, sr= 24_000):
    sample, sample_sr = soundfile.read(path, dtype="float32")
    if sample_sr!=sr:
        sample = ssg.resample_poly(sample, sr, sample_sr)
    return sample

@torch.no_grad()
def encode(mimi, audio, device):
    audio = torch.from_numpy(audio).to(device).unsqueeze(0).unsqueeze(0)
    return mimi.encode_to_latent(audio).squeeze(0).cpu()

def encode_all(mimi, rows, device):
    total = []
    running = 0
    for row in tqdm(rows, desc="Encoding"):
        latent = encode(mimi, load_audio(row["path"]), device)
        row["n_frames"] = latent.shape[0]
        row["start"] = running
        running+= latent.shape[0]
        total.append(latent)
    latents = torch.cat(total)
    save_file({"latents":latents}, "data/latents.safetensors")
    with open("data/metadata.json", 'w', encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)

def add_split(rows):
    books = sorted(set([row["id"].split("-")[0] for row in rows]))
    random.Random(0).shuffle(books)
    val_books = books[:2]
    test_books = books[2:4]

    for row in rows:
        book = row["id"].split("-")[0]
        if book in val_books:
            row["split"] = "val"
        elif book in test_books:
            row['split'] = "test"
        else :
            row["split"] = "train"

def compute_stats(latents, rows):
    train = []
    for row in rows:
        if row["split"] == "train":
            start = row["start"]
            frames = row["n_frames"]
            train.append(latents[start:start+frames])
    train = torch.cat(train)
    mean = train.mean(0)
    std = train.std(0)
    save_file({"mean": mean, "std": std}, "data/stats.safetensors")

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    mimi = load_codec(device)
    rows = read_file("data/LJSpeech-1.1")
    add_split(rows)
    encode_all(mimi, rows, device)
    latents = load_file("data/latents.safetensors")["latents"]
    compute_stats(latents, rows)
    train_tokenizer(rows)