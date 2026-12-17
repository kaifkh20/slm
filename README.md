# SLM — Small Language Model from Scratch

A clean, modular, decoder-only **Small Language Model (SLM)** implemented from scratch in PyTorch. The project covers the complete modern LLM pipeline—from a byte-level Byte Pair Encoding (BPE) tokenizer and sliding-window dataset to causal multi-head self-attention, pre-norm Transformer blocks, training, checkpointing, and autoregressive text generation—without relying on external transformer or tokenizer libraries.

---

## Table of Contents

- [Model & Training Statistics](#model--training-statistics)
- [Architecture Overview](#architecture-overview)
- [Core Concepts](#core-concepts)
  - [1. Byte-Level BPE Tokenization](#1-byte-level-bpe-tokenization)
  - [2. Next-Token Sliding-Window Dataset](#2-next-token-sliding-window-dataset)
  - [3. Token & Positional Embeddings](#3-token--positional-embeddings)
  - [4. Causal Multi-Head Self-Attention](#4-causal-multi-head-self-attention)
  - [5. Feed-Forward Network (FFN)](#5-feed-forward-network-ffn)
  - [6. Pre-Norm Transformer Block & Residual Connections](#6-pre-norm-transformer-block--residual-connections)
  - [7. Language Model Head, Optimization & Checkpointing](#7-language-model-head-optimization--checkpointing)
  - [8. Autoregressive Text Generation](#8-autoregressive-text-generation)
- [Project Structure](#project-structure)
- [Quickstart & Usage](#quickstart--usage)
- [Testing](#testing)

---

## Model & Training Statistics

All figures below are measured directly from the saved checkpoint (`slm.pt`), `src/slm/stats.py`, `src/slm/train.py`, and the `pytest` suite.

### Checkpoint & Hyperparameter Summary (`slm.pt`)

| Metric | Value | Source |
| :--- | :--- | :--- |
| **Total Parameters** | `496,484` | `slm.stats` |
| **Trainable Parameters** | `496,484` (`100%`) | `slm.stats` |
| **Parameter Memory (`float32`)** | `1.89 MB` | `slm.stats` |
| **Vocabulary Size (`V`)** | `356` (`256` UTF-8 bytes + `100` BPE merges) | `slm.pt` |
| **Context Length (`T`)** | `64` tokens | `slm.pt` |
| **Embedding Dimension (`d_model`)** | `128` | `slm.pt` |
| **Attention Heads (`n_heads`)** | `4` (`head_dim = 32`) | `slm.pt` |
| **Transformer Blocks** | `2` | `slm.pt` |
| **FFN Expansion Factor** | `4×` (`128 → 512 → 128`, GELU) | `src/slm/ffn/ffn.py` |
| **Optimizer** | `AdamW` (`lr = 3e-4`, `weight_decay = 0.01`) | `src/slm/trainer/trainer.py` |
| **Gradient Clipping** | `max_grad_norm = 1.0` | `src/slm/trainer/trainer.py` |
| **Training Batch Size / Epochs** | `32` / `1` | `src/slm/train.py` |
| **Recorded Epoch 1 Loss** | `2.1328` (train perplexity ≈ `8.44`) | `slm.pt` (`loss_history`) |

### Training Data Slice (`src/slm/train.py`)

`train.py` loads the first `500` rows of the `text` column from `train.csv` (short children's stories, joined by `"\n\n"`):

| Dataset Metric | Value |
| :--- | :--- |
| **Training Stories** | `500` |
| **Characters** | `403,432` |
| **Raw UTF-8 Bytes** | `404,997` |
| **Encoded BPE Tokens** | `221,957` |
| **BPE Compression Ratio** | `1.825` bytes / token |
| **Sliding-Window Sequences** | `221,893` (`len(tokens) - 64`) |
| **Mini-Batches per Epoch** | `6,935` (`batch_size = 32`) |

### Component Parameter Breakdown

| Component | Parameters | Share of Model |
| :--- | ---: | ---: |
| **Embeddings (Token + Position)** | `53,760` | `10.83%` |
| **Block 0 — Causal Multi-Head Attention** | `66,048` | `13.30%` |
| **Block 0 — Feed-Forward Network** | `131,712` | `26.53%` |
| **Block 0 — LayerNorms (`ln1`, `ln2`)** | `512` | `0.10%` |
| **Block 1 — Causal Multi-Head Attention** | `66,048` | `13.30%` |
| **Block 1 — Feed-Forward Network** | `131,712` | `26.53%` |
| **Block 1 — LayerNorms (`ln1`, `ln2`)** | `512` | `0.10%` |
| **Final LayerNorm** | `256` | `0.05%` |
| **LM Head (`final_projection`)** | `45,924` | `9.25%` |
| **Total** | **`496,484`** | **`100.00%`** |

<details>
<summary>Full layer-by-layer parameter table (<code>uv run python -m slm.stats</code>)</summary>

```text
Layer                                                       Shape                    Parameters
====================================================================================================
embeddings.token_embedding.weight                           (356, 128)                   45,568
embeddings.position_embedding.weight                        (64, 128)                     8,192
slm_transformers.0.attention.wq.weight                      (128, 128)                   16,384
slm_transformers.0.attention.wq.bias                        (128,)                          128
slm_transformers.0.attention.wk.weight                      (128, 128)                   16,384
slm_transformers.0.attention.wk.bias                        (128,)                          128
slm_transformers.0.attention.wv.weight                      (128, 128)                   16,384
slm_transformers.0.attention.wv.bias                        (128,)                          128
slm_transformers.0.attention.wo.weight                      (128, 128)                   16,384
slm_transformers.0.attention.wo.bias                        (128,)                          128
slm_transformers.0.ffn.layers.0.weight                      (512, 128)                   65,536
slm_transformers.0.ffn.layers.0.bias                        (512,)                          512
slm_transformers.0.ffn.layers.2.weight                      (128, 512)                   65,536
slm_transformers.0.ffn.layers.2.bias                        (128,)                          128
slm_transformers.0.layer_norm1.weight                       (128,)                          128
slm_transformers.0.layer_norm1.bias                         (128,)                          128
slm_transformers.0.layer_norm2.weight                       (128,)                          128
slm_transformers.0.layer_norm2.bias                         (128,)                          128
slm_transformers.1.attention.wq.weight                      (128, 128)                   16,384
slm_transformers.1.attention.wq.bias                        (128,)                          128
slm_transformers.1.attention.wk.weight                      (128, 128)                   16,384
slm_transformers.1.attention.wk.bias                        (128,)                          128
slm_transformers.1.attention.wv.weight                      (128, 128)                   16,384
slm_transformers.1.attention.wv.bias                        (128,)                          128
slm_transformers.1.attention.wo.weight                      (128, 128)                   16,384
slm_transformers.1.attention.wo.bias                        (128,)                          128
slm_transformers.1.ffn.layers.0.weight                      (512, 128)                   65,536
slm_transformers.1.ffn.layers.0.bias                        (512,)                          512
slm_transformers.1.ffn.layers.2.weight                      (128, 512)                   65,536
slm_transformers.1.ffn.layers.2.bias                        (128,)                          128
slm_transformers.1.layer_norm1.weight                       (128,)                          128
slm_transformers.1.layer_norm1.bias                         (128,)                          128
slm_transformers.1.layer_norm2.weight                       (128,)                          128
slm_transformers.1.layer_norm2.bias                         (128,)                          128
final_layer_norm.weight                                     (128,)                          128
final_layer_norm.bias                                       (128,)                          128
final_projection.weight                                     (356, 128)                   45,568
final_projection.bias                                       (356,)                          356
```

</details>

---

## Architecture Overview

`SLM` follows a **GPT-style decoder-only Pre-Norm Transformer** architecture:

```mermaid
flowchart TD
    A["Raw Text"] --> B["BPE Tokenizer (256 UTF-8 bytes + num_merges)"]
    B --> C["Token IDs: (B, T)"]
    C --> D["SLMEmbedding: Token Embedding + Positional Embedding → (B, T, d_model)"]

    subgraph Block ["SLMTransformer × N (Pre-Norm Block)"]
        direction TB
        E["LayerNorm 1"] --> F["Causal Multi-Head Self-Attention (n_heads, head_dim)"]
        F --> G["Residual Add (+)"]
        G --> H["LayerNorm 2"]
        H --> I["Feed-Forward Network (d_model → 4·d_model → GELU → d_model)"]
        I --> J["Residual Add (+)"]
    end

    D --> Block
    Block --> K["Final LayerNorm"]
    K --> L["LM Head: Linear(d_model → vocab_size)"]
    L --> M["Logits: (B, T, vocab_size)"]
    M --> N["Training: CrossEntropyLoss vs. Shifted Targets"]
    M --> O["Inference: Last-Token Argmax → Append → Repeat"]
```

---

## Core Concepts

### 1. Byte-Level BPE Tokenization
Implemented in `src/slm/tokenizer/bpe.py` (`BPE`):
- **Universal UTF-8 Base Vocabulary**: Every string is first encoded into UTF-8 bytes (`0–255`), guaranteeing zero out-of-vocabulary (`<unk>`) failures on any Unicode text.
- **Iterative Pair Merging (`train`)**: Counts adjacent token pairs (`Counter(zip(...))`), selects the highest-frequency pair, allocates a new token ID (`256 + i`) for the merged byte tuple if unseen, and records `(left, right) -> merged_id` in `merge_rules`.
- **Deterministic Replay (`encode` / `decode`)**: `encode()` converts text to bytes and replays `merge_rules` in insertion order; `decode()` maps each token ID back to its byte tuple and decodes UTF-8 losslessly.
- **Serialization**: `state_dict()` and `load_state_dict()` persist `num_merges`, bidirectional byte/ID maps, and `merge_rules` directly inside model checkpoints.

### 2. Next-Token Sliding-Window Dataset
Implemented in `src/slm/dataset/dataset.py` (`SLMDataset`):
- Converts the encoded corpus into a contiguous 1D tensor of token IDs.
- For each index `idx` in `[0, len(tokens) - context_length)`, yields an input sequence `x` and a target sequence `y` shifted right by one token:
  - `x = tokens[idx : idx + T]`
  - `y = tokens[idx + 1 : idx + 1 + T]`
- This allows every forward pass over `T` tokens to compute `T` simultaneous next-token predictions.

### 3. Token & Positional Embeddings
Implemented in `src/slm/embeddings/embeddings.py` (`SLMEmbedding`):
- **Token Embeddings**: `nn.Embedding(vocab_size, d_model)` maps discrete token IDs to dense vectors.
- **Learned Positional Embeddings**: `nn.Embedding(max_seq_len, d_model)` encodes absolute positions `0, 1, ..., T-1` so self-attention—which is otherwise permutation-equivariant—can distinguish token order.
- The combined input representation is `token_embeddings(x) + position_embeddings(0..T-1)` with shape `(B, T, d_model)`.

### 4. Causal Multi-Head Self-Attention
Implemented in `src/slm/attention/attention.py` (`SLMAttention`):
1. **Q, K, V Projections**: Linear layers `wq`, `wk`, `wv` map `(B, T, d_model)` to queries, keys, and values.
2. **Head Splitting**: Reshapes and transposes tensors into `(B, n_heads, T, head_dim)` where `head_dim = out_dim // n_heads`, letting each head attend to a distinct subspace in parallel.
3. **Scaled Dot-Product Attention**: Computes similarity scores `Q @ K^T / sqrt(head_dim)` (`(B, H, T, T)`). Dividing by $\sqrt{\text{head\_dim}}$ stabilizes variance before softmax.
4. **Causal Masking**: Uses a lower-triangular boolean matrix `torch.tril(ones(T, T))` and fills future positions (`~mask`) with `-inf` so token `t` can only attend to positions `<= t`.
5. **Aggregation & Head Mixing**: Applies `softmax(..., dim=-1)`, multiplies by `V`, merges heads back to `(B, T, out_dim)`, and applies output projection `wo`.

### 5. Feed-Forward Network (FFN)
Implemented in `src/slm/ffn/ffn.py` (`SLMFeedForwardNetwork`):
- Applies a two-layer position-wise MLP independently at every sequence step:
  $$\text{FFN}(x) = W_2\,\text{GELU}(W_1 x + b_1) + b_2$$
- Expands `d_model -> 4 * d_model` (`128 -> 512`), applies smooth `GELU` nonlinearity, and projects back `4 * d_model -> d_model`.

### 6. Pre-Norm Transformer Block & Residual Connections
Implemented in `src/slm/transformer/transformer.py` (`SLMTransformer`) and stacked in `src/slm/slm/slm.py` (`SLM`):
- Uses the **Pre-LayerNorm** formulation rather than Post-LayerNorm:
  - $x' = x + \text{Attention}(\text{LayerNorm}_1(x))$
  - $y = x' + \text{FFN}(\text{LayerNorm}_2(x'))$
- Residual skip connections create direct gradient highways during backpropagation, while `final_layer_norm` in `SLM` normalizes the final block's output before the vocabulary projection.

### 7. Language Model Head, Optimization & Checkpointing
Implemented in `src/slm/slm/slm.py` and `src/slm/trainer/trainer.py` (`SLMTrainer`):
- **LM Head**: `final_projection` (`nn.Linear(d_model, vocab_size)`) maps hidden states `(B, T, d_model)` to unnormalized vocabulary logits `(B, T, vocab_size)`.
- **Loss & Optimization**: Flattens predictions to `(B*T, V)` and targets to `(B*T)` for `CrossEntropyLoss`, updates weights with `AdamW`, and clips global gradient norms (`clip_grad_norm_`) at `max_grad_norm = 1.0`.
- **Self-Contained Checkpoints**: `SLMTrainer.save()` and `load()` bundle architecture hyperparameters, `model_state_dict`, `tokenizer_state_dict`, and `loss_history` into a single `.pt` artifact.

### 8. Autoregressive Text Generation
Implemented in `SLMTrainer.generate`:
1. Encodes the prompt with the trained `BPE` tokenizer.
2. Iteratively runs `model.eval()` under `torch.no_grad()` for `max_new_tokens` steps.
3. Crops the sequence to the trailing `context_length` window (`x[:, -context_length:]`) so positional indices never exceed `max_seq_len`.
4. Reads next-token logits at the final position (`logits[:, -1, :]`), selects the greedy highest-scoring token via `argmax`, appends it to the sequence, and decodes the full token list back to UTF-8 text.

---

## Project Structure

```text
slm/
├── Makefile                         # Common workflows: train, run, sample, stats, test
├── pyproject.toml                   # Project metadata & dependencies (torch, numpy, pandas, pytest)
├── slm.pt                           # Pretrained checkpoint (496,484 params)
├── train.csv                        # Story corpus used by train.py
└── src/slm/
    ├── train.py                     # Loads 500 stories from train.csv, trains SLM, saves slm.pt
    ├── generate.py                  # Interactive CLI prompt loop
    ├── sample.py                    # Generates a 200-token sample from "Once upon a time"
    ├── stats.py                     # Prints layer shapes, parameter counts, and memory footprint
    ├── tokenizer/bpe.py             # Byte-level BPE tokenizer
    ├── dataset/dataset.py           # Next-token sliding-window PyTorch Dataset
    ├── embeddings/embeddings.py     # Token + learned positional embeddings
    ├── attention/attention.py       # Causal multi-head self-attention
    ├── ffn/ffn.py                   # 4x GELU feed-forward network
    ├── transformer/transformer.py   # Pre-Norm Transformer block
    ├── slm/slm.py                   # Top-level SLM module
    ├── trainer/trainer.py           # End-to-end training, generation, save/load orchestration
    └── tests/                       # 173 unit tests across all core modules
```

---

## Quickstart & Usage

### Prerequisites
- Python `>= 3.10`
- [`uv`](https://docs.astral.sh/uv/) (used by the `Makefile`) or an activated virtual environment with `torch`, `numpy`, `pandas`, and `pytest`.

### Makefile Commands

```bash
make train    # Train BPE + SLM on 500 stories from train.csv and save slm.pt
make stats    # Print layer-wise shapes, parameter counts, and memory usage for slm.pt
make sample   # Generate a 200-token story continuation from "Once upon a time"
make run      # Start an interactive prompt-response CLI loop (type 'exit' or 'quit' to stop)
make test     # Run the full pytest suite
```

### Example Sample Output (`make sample`)

Running `make sample` against the included `slm.pt` checkpoint (`1` epoch on `500` stories, greedy `argmax` decoding) outputs:

```text
Once upon a time, there was a little girl named Jack. Jill was so excited, he decided to take a bit special and dress. John was so excited, he decided to take a big hug and soon found a big hug and soon found a big hug and soon found a big hug and soon found a big hug and soon found a big hug and soon found a big hug and soon found a big hug and soon found a bi
```

> **Note:** Because `SLMTrainer.generate` uses deterministic `argmax` (greedy decoding) on a `496K`-parameter model trained for `1` epoch, the output captures story phrasing early and eventually enters a greedy repetition loop. Increasing epochs, corpus size, or adding temperature/top-$k$ sampling reduces repetition.

### Python API

```python
from slm.trainer.trainer import SLMTrainer

# Train from scratch
trainer = SLMTrainer(
    num_merges=100,
    context_length=64,
    d_model=128,
    n_heads=4,
    n_transformer_blocks=2,
    batch_size=32,
    epochs=1,
    learning_rate=3e-4,
)
trainer.train(training_text)
trainer.save("slm.pt")

# Load checkpoint & generate
loaded = SLMTrainer().load("slm.pt")
print(loaded.generate("Once upon a time", max_new_tokens=100))
```

---

## Testing

The test suite contains **173 unit tests** covering tokenization, dataset windowing, embeddings, causal attention masking/shapes, and Transformer block behavior:

| Test File | Tests | Scope |
| :--- | ---: | :--- |
| `src/slm/tests/test_bpe.py` | `61` | UTF-8 encoding, merges, round-trip encode/decode, state serialization |
| `src/slm/tests/test_transformer.py` | `50` | Pre-Norm residuals, LayerNorm placement, gradients, `state_dict`, CUDA checks |
| `src/slm/tests/test_embeddings.py` | `29` | Token/position lookup, shape invariants, gradients, sequence bounds |
| `src/slm/tests/test_attention.py` | `18` | Head splitting, scaling, causal masking (no future leakage), projections |
| `src/slm/tests/test_dataset.py` | `15` | Sliding-window length, 1-token shift alignment, indexing |
| **Total** | **`173`** | `171 passed, 2 skipped` on CPU (`test_transformer_on_cuda`, `test_cuda_backward_pass`) |

Run the suite with:

```bash
make test
```
