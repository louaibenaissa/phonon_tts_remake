import sys

import sentencepiece as spm
import soundfile
import torch
from pocket_tts.modules.stateful_module import init_states
from safetensors.torch import load_file

from .dataset import LJDataset
from .model import PhononModel
from .prepare_data import load_codec
from .transformer import ModelConfig


@torch.no_grad()
def decode(mimi, latents):
    for name, module in mimi.named_modules():
        module._module_absolute_name = name
    length = int(len(latents) * mimi.encoder_frame_rate / mimi.frame_rate) + 16
    state = init_states(mimi, batch_size=1, sequence_length=length)
    state = {k: {n: t.to(latents.device) for n, t in s.items()} for k, s in state.items()}
    return mimi.decode_from_latent(latents[None], state)[0, 0].cpu().numpy()


if __name__ == "__main__":
    text = sys.argv[1] if len(sys.argv) > 1 else "I am very unsatisfied with your performance"
    weights = sys.argv[2] if len(sys.argv) > 2 else "data/phonon.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sp = spm.SentencePieceProcessor(model_file="data/tokenizer.model")
    stats = load_file("data/stats.safetensors")
    mean, std = stats["mean"].to(device), stats["std"].to(device)
    mimi = load_codec(device)

    # 1. a real val clip: checks the decoder alone
    _, real = LJDataset("data", "val")[0]
    soundfile.write("real.wav", decode(mimi, real.to(device) * std + mean), 24_000)

    # 2. your model
    model = PhononModel(ModelConfig(vocab_size=sp.get_piece_size())).to(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()

    text_ids = torch.tensor(sp.encode(text) + [2], device=device)
    latents = model.generate(text_ids, max_frames=250, threshold=0.0)
    print(f"{len(latents)} frames = {len(latents) / 12.5:.1f} s")
    soundfile.write("out.wav", decode(mimi, latents * std + mean), 24_000)