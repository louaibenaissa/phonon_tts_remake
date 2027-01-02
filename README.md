# Phonon

Phonon is a compact text-to-speech model implemented from scratch in PyTorch. It generates speech autoregressively as a sequence of continuous latent vectors: a causal transformer encodes the text and the past latents (with an optional voice prompt), and a flow matching head samples the next latent in a single step.

## Current state

The full pipeline is in place, from raw audio to synthesized speech:

- **data**: LJSpeech is encoded into latents with the Mimi codec from [Pocket TTS](https://github.com/kyutai-labs/pocket-tts), split by book, and tokenized with a SentencePiece model;
- **model**: a causal transformer with rotary position embeddings, a flow head conditioned through adaptive layer normalization, and a stop head;
- **objectives**: flow matching, Lagrangian self-distillation and stop prediction;
- **training**: a complete loop with validation and checkpointing, which has produced a first set of weights;
- **synthesis**: a script that turns a sentence into a 24 kHz WAV file;
- **experiments**: a 1D toy validating the one-step formulation, and seven notebooks comparing prediction heads and training settings.

Current limitations:

- the trained model has not been evaluated quantitatively yet;
- the voice prompt is supported by the model but not used in training, so the model only learns the single LJSpeech voice;
- generation recomputes the whole sequence at every frame (no key-value cache);
- weights and data are not included in the repository.

## Architecture

```
 voice (Tv, 512)        text ids (Tt)      [BOS, past latents] (T+1, 32)
    optional
        │                     │                        │
     linear               embedding                 linear
        └─────────────────────┼────────────────────────┘
                              ▼
                      causal transformer
                              │
                         c (T+1, 512)
                    ┌─────────┴─────────┐
                    ▼                   ▼
                flow head           stop head
              (next latent)       (end of speech)
```

The inputs are projected to a shared dimension and concatenated into one sequence. Sequences of different lengths are padded on the right, which needs no mask since the transformer is causal. For each latent position, the transformer produces a context vector $c$, which conditions the flow head and feeds the stop head.

| Component | Parameters | Configuration |
|---|---|---|
| Transformer | 18.9M | 6 pre-norm layers, 8 heads, width 512, MLP 2048 |
| Flow head | 9.5M | 6 residual MLP blocks, width 512 |
| Text embedding | 0.5M | 1000 tokens |
| Projections, BOS, stop head | 0.3M | |
| **Total** | **29.2M** | |

## Mathematical formulation

Conditioning on $c$ is omitted from the notation below.

### Flow matching

Let $x_0 \sim \mathcal{N}(0, I)$ be noise and $x_1$ a speech latent, joined by a linear path:

$$x_t = x_0 + t\,(x_1 - x_0), \qquad t \in [0, 1]$$

Regressing the velocity $x_1 - x_0$ yields the field $v(x_t, t) = \mathbb{E}[x_1 - x_0 \mid x_t]$. Integrating $\frac{dx_t}{dt} = v(x_t, t)$ from $0$ to $1$ transports noise to data, but generally requires many network evaluations.

### One-step generation

To avoid this integration, the flow head models the average velocity $u(x, s, t)$ between two times $s \le t$, which defines the flow map:

$$X_{s,t}(x) = x + (t - s)\,u(x, s, t)$$

On the diagonal, $u(x, t, t) = v(x, t)$, so a single network represents both quantities. It is trained with two objectives.

**Flow matching** learns the instantaneous velocity:

$$\mathcal{L}_1 = \mathbb{E}\,\big\| u(x_t, t, t) - (x_1 - x_0) \big\|^2$$

**Lagrangian self-distillation (LSD)** requires the endpoint of the map to move at the velocity of the flow:

$$\mathcal{L}_2 = \mathbb{E}\,\big\| \partial_t X_{s,t}(x_s) - \mathrm{sg}\big[u(X_{s,t}(x_s), t, t)\big] \big\|^2$$

where $\mathrm{sg}$ denotes stop-gradient. The network acts as its own teacher, and the time derivative is computed with a forward-mode Jacobian-vector product (`torch.func.jvp`).

A latent is then sampled with one evaluation:

$$x_1 = x_0 + u(x_0, 0, 1)$$

### Stop prediction

End of speech is a binary classification at each latent position, trained with binary cross-entropy ($\mathcal{L}_3$). The target is 1 at the final position and 0 elsewhere.

### Total loss

$$\mathcal{L} = \mathcal{L}_1 + \mathcal{L}_2 + 0.1\,\mathcal{L}_3$$

### Conditioning

The flow head combines the context vector with embeddings of both times:

$$z = W c + \tfrac{1}{2}\big(\mathrm{emb}(s) + \mathrm{emb}(t)\big)$$

Each block derives a shift $\beta$, a scale $\gamma$ and a gate $\alpha$ from $z$:

$$h \leftarrow h + \alpha \odot \mathrm{MLP}\big((1 + \gamma) \odot \mathrm{norm}(h) + \beta\big)$$

## Data

[LJSpeech](https://keithito.com/LJ-Speech-Dataset/) contains 13,100 clips read by a single speaker. Each clip is resampled to 24 kHz and encoded into 32-dimensional latents at 12.5 frames per second, then normalized with the mean and standard deviation of the training set.

Validation and test use books that are absent from the training set:

| Split | Books | Clips | Duration |
|---|---|---|---|
| Train | 46 | 11,999 | 22.0 h |
| Validation | 2 | 574 | 1.1 h |
| Test | 2 | 527 | 1.0 h |

The tokenizer is a 1000-token unigram model trained on the training transcripts only.

## Training

| Setting | Value |
|---|---|
| Optimizer | AdamW, learning rate 2e-4 |
| Batch size | 64 |
| Epochs | 80 |
| Dropout | 0.1 |
| Gradient clipping | 1.0 |

Two measures push the model to rely on the text rather than simply continue the past audio:

- **noisy past**: each past latent $x$ is replaced by $\sqrt{1-k}\,x + \sqrt{k}\,\varepsilon$, with $k \sim \mathcal{U}(0, 1)$ and $\varepsilon \sim \mathcal{N}(0, I)$, while the targets stay clean;
- **text dropout**: the text is removed from 15% of the examples, keeping only the end-of-text token.

The weights with the lowest validation $\mathcal{L}_1 + \mathcal{L}_2$ are saved to `data/phonon.pt`, and those of the latest epoch to `data/phonon_last.pt`.

## Experiments

The notebooks in `notebooks/experiences/` (in French, designed for Kaggle) cover the study behind these choices. They are committed without outputs, so they must be run to reproduce the figures.

| Notebook | Content |
|---|---|
| `01_donnees_et_latents` | Corpus analysis, splits, tokenizer, latents and codec quality ceiling |
| `02_entrainement` | Comparison of regression, flow matching and LSD heads |
| `03_essais` | Remedies against overfitting: noisy past, smaller vocabulary, higher dropout |
| `04_combinaison` | Noisy past and 1000-token vocabulary combined, at two noise levels |
| `05_comparaison` | The three heads compared again with the selected settings |
| `06_guidage` | Guidance tuned separately for each head |
| `07_graines` | Robustness of the ranking across training seeds |

## Repository structure

```
src/phonon/
├── prepare_data.py  Latent encoding, splits, statistics, tokenizer
├── dataset.py       LJSpeech dataset and batching
├── transformer.py   Transformer, rotary embeddings, ModelConfig
├── flow_head.py     Flow head and time embeddings
├── model.py         Full model and generation
├── loss.py          Training objectives
├── train.py         Training and validation loop
├── speak.py         Speech synthesis from text
└── toy_flow.py      1D flow matching and LSD experiment
notebooks/experiences/   Experiment notebooks
out.wav                  Sample output of speak.py
real.wav                 Validation clip encoded then decoded by the codec, for reference
```

## Usage

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). A GPU is used when available. Run all commands from the repository root.

```bash
uv sync
```

**1. Prepare the data.** Download and extract LJSpeech into `data/LJSpeech-1.1/`, then encode it. The codec weights are downloaded from Hugging Face.

```bash
mkdir -p data
curl -L https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2 | tar -xj -C data
uv run python -m phonon.prepare_data
```

**2. Train.**

```bash
uv run python -m phonon.train
```

**3. Synthesize.** This needs the prepared data and a trained checkpoint. It writes `out.wav` (the generated speech, up to 20 s) and `real.wav` (the codec reference), overwriting existing files.

```bash
uv run python -m phonon.speak "Hello, this is Phonon."
uv run python -m phonon.speak "Hello, this is Phonon." data/phonon_last.pt   # other weights
```

**Toy experiment.** Trains the 1D models and plots 50-step and 1-step samples.

```bash
uv run python -m phonon.toy_flow
```

Computing the training objectives directly:

```python
import torch
from phonon.model import PhononModel
from phonon.loss import phonon_loss

model = PhononModel()

# one tensor per example, lengths may differ
text_ids = [torch.randint(4, 4001, (10,)), torch.randint(4, 4001, (14,))]
latents = [torch.randn(15, 32), torch.randn(20, 32)]

cs, stops = model(text_ids, latents)
flow_loss, lsd_loss, stop_loss = phonon_loss(model.flow, cs, stops, latents)
```
