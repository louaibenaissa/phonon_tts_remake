# Phonon

Phonon is a compact text-to-speech model implemented from scratch in PyTorch. It generates speech autoregressively as a sequence of continuous latent vectors: a causal transformer encodes the voice prompt, the text and the past latents, and a flow matching head samples the next latent in a single step.

## Current state

The repository currently contains:

- the causal transformer with rotary position embeddings;
- the flow head, conditioned through adaptive layer normalization;
- the complete model, with its autoregressive generation loop;
- the training objectives: flow matching, Lagrangian self-distillation and stop prediction;
- a 1D toy experiment validating the one-step formulation;
- the initial training setup (model and optimizer).

## Architecture

```
 voice (B, Tv, 512)    text ids (B, Tt)    [BOS, past latents] (B, T+1, 32)
        │                     │                        │
     linear               embedding                 linear
        └─────────────────────┼────────────────────────┘
                              ▼
                      causal transformer
                              │
                       c (B, T+1, 512)
                    ┌─────────┴─────────┐
                    ▼                   ▼
                flow head           stop head
              (next latent)       (end of speech)
```

The inputs are projected to a shared dimension and concatenated into one sequence. For each latent position, the transformer produces a context vector $c$, which conditions the flow head and feeds the stop head.

| Component | Parameters | Configuration |
|---|---|---|
| Transformer | 18.9M | 6 pre-norm layers, 8 heads, width 512, MLP 2048 |
| Flow head | 9.5M | 6 residual MLP blocks, width 512 |
| Text embedding | 2.0M | 4001 tokens |
| Projections, BOS, stop head | 0.3M | |
| **Total** | **30.7M** | |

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

### Conditioning

The flow head combines the context vector with embeddings of both times:

$$z = W c + \tfrac{1}{2}\big(\mathrm{emb}(s) + \mathrm{emb}(t)\big)$$

Each block derives a shift $\beta$, a scale $\gamma$ and a gate $\alpha$ from $z$:

$$h \leftarrow h + \alpha \odot \mathrm{MLP}\big((1 + \gamma) \odot \mathrm{norm}(h) + \beta\big)$$

## Repository structure

```
src/phonon/
├── transformer.py   Transformer, rotary embeddings, ModelConfig
├── flow_head.py     Flow head and time embeddings
├── phonon.py        Full model and generation
├── loss.py          Training objectives
├── train.py         Training setup
└── toy_flow.py      1D flow matching and LSD experiment
```

## Usage

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m phonon.phonon      # generate latents from random inputs, untrained weights
uv run python -m phonon.toy_flow    # train the toy models and plot 50-step and 1-step samples
```

Computing the training objectives:

```python
import torch
from phonon.phonon import PhononModel
from phonon.loss import phonon_loss

model = PhononModel()

voice = torch.randn(2, 20, 512)              # voice prompt features
text_ids = torch.randint(4, 4001, (2, 10))   # token ids
latents = torch.randn(2, 15, 32)             # target latents

flow_loss, lsd_loss, stop_loss = phonon_loss(model, voice, text_ids, latents)
```
