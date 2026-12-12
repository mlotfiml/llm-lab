# llm-lab: Structure Plan

Status: **planned, nothing implemented yet.** This document is the contract for how the codebase is organized. Update it when decisions change, and say so in the commit message.

## 1. Purpose and principles

The goal is to build a GPT-style language model from scratch in PyTorch, train it on a single 6 GB laptop GPU, profile and optimize it, extend it (RoPE, RMSNorm, SwiGLU, KV cache, Mixture of Experts), and then fine-tune small open models for structured extraction.

Principles:

1. **Hand-write the core.** Model, training loop, sampler, and BPE tokenizer are written by me. Scaffolding, CI, and boilerplate can be generated.
2. **Thin vertical slice first.** A character-level GPT that trains end to end, logs, and checkpoints comes before any refinement.
3. **Extensibility through config and a registry,** not through deep abstraction. Components are chosen by name in a YAML config. No plugin systems.
4. **Measure everything.** Every change gets a before/after number in `results.md`.
5. **Tests mirror the source tree** and encode properties (causality, overfit-one-batch, equivalence with PyTorch), not only shapes.
6. **Reproducible runs.** Seeds, config snapshot, and git SHA are saved with every experiment.

## 2. Repository layout

```
llm-lab/
├── pyproject.toml
├── uv.lock
├── Makefile
├── README.md
├── AGENTS.md
├── results.md                 # one row per experiment
├── .pre-commit-config.yaml
├── .github/workflows/ci.yml
├── docs/
│   └── structure_plan.md      # this file
├── configs/                   # YAML: model sizes and training runs
├── scripts/                   # thin CLI entry points (train, sample, benchmark)
├── experiments/               # one folder per run (git-ignored except .gitkeep)
├── src/llmlab/
│   ├── config.py             # Pydantic run configuration models and YAML loading
│   ├── generate.py
│   ├── data/                  # tokenizer, prepare, loader
│   ├── model/                 # norm, rope, attention, ffn, block, gpt, registry
│   ├── train/                 # trainer, optim, checkpoint
│   ├── eval/                  # metrics
│   └── utils/                 # seed, logging, profiling
└── tests/
    └── llmlab/                # mirrors src/llmlab exactly
        ├── data/
        ├── model/
        ├── train/
        ├── eval/
        └── utils/
```

Conventions:

- A source file `src/llmlab/model/attention.py` has its tests in `tests/llmlab/model/test_attention.py`.
- Scripts contain argument parsing and wiring only. Logic lives in the package.
- Fine-tuning with Hugging Face (Phase 3) gets its own subpackage (`src/llmlab/finetune/`) when that phase starts, to keep it separate from the from-scratch model code.

## 3. Notation

Shapes in docstrings use: **B** batch size, **T** sequence length, **C** model (embedding) width, **H** number of heads, **D** head dimension (C / H), **V** vocabulary size, **E** number of experts.

## 4. Modules and responsibilities

### Configuration: `config.py`

Pydantic models: `RunConfig` nests `ModelConfig`, `TrainConfig`, and `DataConfig`.
Configurations are loaded from YAML and validated as one unit. Every component choice is a
string field so that experiments differ only by config.

`ModelConfig` owns architecture choices; `TrainConfig` owns optimization and execution
settings; `DataConfig` owns the prepared-dataset location and batching settings. Cross-config
validation enforces invariants such as `d_model % n_head == 0` and
`data.block_size <= model.max_seq_len`.

Prepared corpus metadata is the source of truth for `vocab_size`. Run setup injects that value
into the model configuration or validates an explicitly configured expected value before model
construction.

`ModelConfig` fields (planned):

| Field | Meaning | Values |
|---|---|---|
| `vocab_size`, `n_layer`, `n_head`, `d_model`, `max_seq_len` | size of the model | integers |
| `d_ff` | intermediate width of the selected feed-forward network | positive integer |
| `norm` | normalization type | `layernorm`, `rmsnorm` |
| `pos` | positional encoding | `learned`, `rope` |
| `ffn` | feed-forward type | `gelu_mlp`, `swiglu`, `moe` |
| `dropout`, `bias`, `tie_embeddings` | misc options | |
| `moe` (sub-config, optional) | `n_experts`, `top_k`, aux-loss weights | only when `ffn: moe` |

### Data: `data/`

| Module | Responsibility |
|---|---|
| `tokenizer.py` | Character-level tokenizer first, then my own BPE. Encode text to ids, decode ids to text, save/load vocabulary. For real runs, `tiktoken` or `tokenizers` can be used for comparison. |
| `prepare.py` | Raw text to token ids stored as a flat binary file (memory-mapped, `uint16` when V < 65536), with a train/validation split made without leakage. |
| `loader.py` | Random-batch sampler over the memory-mapped file. Returns `x, y` of shape (B, T) with `y` shifted by one position. Resumable and deterministic given a seed. |

### Model: `model/`

| Module | Responsibility | Input to output |
|---|---|---|
| `norm.py` | LayerNorm and RMSNorm. Statistics are computed in float32. | (B, T, C) to (B, T, C) |
| `rope.py` | Rotary position embeddings: precompute rotation tables and apply them to Q and K only. | Q, K: (B, H, T, D) to same |
| `attention.py` | Multi-head causal self-attention. Manual version first (explicit mask before softmax), later switchable to `F.scaled_dot_product_attention`. Optional KV cache hook (see section 6). | (B, T, C) to (B, T, C) |
| `ffn.py` | Feed-forward variants: GELU MLP, SwiGLU, later MoE. **Every FFN returns `(output, aux)`.** | (B, T, C) to ((B, T, C), dict) |
| `block.py` | One transformer block: pre-norm, attention, residual, pre-norm, FFN, residual. Builds its parts from config through the registry. | (B, T, C) to ((B, T, C), dict) |
| `gpt.py` | Token embedding, optional learned positions, stack of blocks, final norm, output head (optionally tied to embedding), weight initialization (including scaled init of residual projections). | ids (B, T) to (logits (B, T, V), aux dict) |
| `registry.py` | Maps config strings to classes for norms, positional encodings, and FFNs. | |

### Training: `train/`

| Module | Responsibility |
|---|---|
| `trainer.py` | The training loop: gradient accumulation, bf16 autocast, gradient clipping, periodic evaluation, logging, checkpointing, resume. Computes total loss as cross-entropy plus the weighted sum of any auxiliary losses returned by the model. |
| `optim.py` | AdamW with parameter groups (weight decay only on 2-D weights, not on biases and norms), fused implementation on GPU, warmup + cosine learning-rate schedule. |
| `checkpoint.py` | Save and load model, optimizer, scheduler, RNG state, data-loader position, step, and config. A resumed run must continue as if never interrupted. |

### Evaluation and generation

| Module | Responsibility |
|---|---|
| `eval/metrics.py` | Validation loss (in `eval()` mode with no gradients), perplexity. Later: task metrics for structured extraction (JSON validity, per-field accuracy). |
| `generate.py` | Sampling with temperature, top-k, and top-p. Later: KV-cache decoding, verified to produce identical output to uncached generation. |

### Utilities: `utils/`

| Module | Responsibility |
|---|---|
| `seed.py` | Seed Python, NumPy, and PyTorch; helper for deterministic runs. |
| `logging.py` | Console logging and TensorBoard writer setup. |
| `profiling.py` | Thin wrappers around `torch.profiler`, timing helpers, tokens/sec and peak-VRAM measurement, and an MFU estimate. |

## 5. Extension point for Mixture of Experts

The interface decision that keeps MoE a config change later:

- Every FFN module returns `(output, aux)`, where `aux` is a dict. Dense FFNs return an empty dict.
- `Block.forward` and `GPT.forward` propagate the dicts upward, merging them across layers (for example, summing losses and collecting per-layer expert counts under distinct keys).
- The trainer treats the contents of `aux` generically:
  - entries whose names end in `_loss` are added to the total loss, scaled by their configured coefficient (for example `load_balance_loss`, `router_z_loss`);
  - other entries (for example `expert_counts`) are only logged.
- The registry maps `ffn: moe` to the MoE layer: a router (linear layer producing E scores per token), E expert FFNs, and top-k dispatch. The first version loops over experts. Batched dispatch and a Triton grouped-matmul kernel come later as an optimization.
- Parameter counts must be reported both as **total** and **active per token**, so dense and MoE models can be compared fairly.

## 6. Planned hook for the KV cache

Attention accepts an optional per-layer cache and returns the updated one, so `generate.py` can switch from full recomputation to cached decoding without changing the model's structure. During training the cache argument stays unused. The detailed interface (shape and layout of the cache, how positions are tracked with RoPE) is decided when this milestone starts.

## 7. Data flow

```
raw text
  -> tokenizer.py (encode)
  -> prepare.py (train.bin, val.bin; uint16 token ids)
  -> loader.py (x, y batches of shape (B, T))
  -> gpt.py (logits (B, T, V), aux)
  -> trainer.py (cross-entropy + aux losses, backward, optimizer step)
  -> checkpoint.py / logging / eval
```

## 8. Testing strategy

Tests mirror the source tree and carry markers: `gpu` (needs CUDA) and `slow`. CI runs `pytest -m "not gpu and not slow"` on a CPU runner. Property tests that matter most:

1. **Initial loss:** with a freshly initialized model, the loss is close to ln(V).
2. **Overfit one batch:** the model drives the loss on a single fixed batch close to zero.
3. **Causality:** changing a future token does not change the outputs at earlier positions.
4. **Equivalence:** my attention matches `F.scaled_dot_product_attention`; my norms match PyTorch's within tolerance.
5. **Resume:** a run that is saved and resumed matches an uninterrupted run.
6. **RoPE:** attention scores depend only on relative position.
7. **Later:** cached generation equals uncached generation; MoE with `top_k = E` and equal weights behaves like an averaged dense layer; expert utilization is balanced when the balancing loss is on.

## 9. Experiments and results

- Each run lives in `experiments/YYYY-MM-DD_short-name/` containing the config snapshot, git SHA, logs, TensorBoard files, and a short `notes.md`. These folders are git-ignored.
- `results.md` has one row per experiment: **date | change | expected | actual | notes.** The "expected" column is written before the run.
- Benchmarks always record: tokens/sec, peak VRAM, GPU model, precision, batch size, sequence length, and whether `torch.compile` was on.

## 10. Hardware budget (6 GB laptop GPU)

- Default size for the first model: about 10M parameters (for example, 6 layers, 6 heads, width 384, context 256, character-level vocabulary).
- With a 50k-token vocabulary, the embedding matrix alone becomes a large share of a small model. For small runs prefer a smaller custom BPE vocabulary (a few thousand tokens).
- Parameters, gradients, and optimizer state are small at this scale. **Activations dominate memory,** so use small micro-batches with gradient accumulation, bf16, and gradient checkpointing if needed.
- Plug in the laptop and use a high-performance power mode when benchmarking, otherwise timings are noisy.

## 11. Build order (milestones)

| # | Milestone | Contents |
|---|---|---|
| M0 | Vertical slice | Config, char-level tokenizer, prepare, loader, learned positions, LayerNorm, GELU MLP, minimal training loop, sampling, checkpointing |
| M1 | Correctness | Core property tests, overfit-one-batch, loss sanity, resume test |
| M2 | Modernize | RMSNorm, RoPE, SwiGLU, my own BPE, better optimizer groups and schedule |
| M3 | Efficiency | bf16, SDPA, `torch.compile`, profiling hooks, memory analysis, results table |
| M4 | Inference | KV cache and cached generation |
| M5 | MoE | Router, experts, load balancing, fair dense vs MoE comparison, batched dispatch |
| M6 | Fine-tuning | Separate `finetune/` subpackage: LoRA/QLoRA on a small open model for structured extraction, evaluation against prompting baselines |

## 12. Out of scope for now

Distributed training (revisited after the single-GPU work), custom CUDA kernels (Phase 4 of the learning plan, separate folder when it starts), serving infrastructure, and hyperparameter search.

## 13. Open questions and decisions log

| Date | Question or decision | Status |
|---|---|---|
| | Which dataset after Tiny Shakespeare (TinyStories or another)? | open |
| | Custom BPE vocabulary size for small runs? | open |
| | Experiment tracking: TensorBoard only, or add Weights & Biases? | open (TensorBoard for now) |
| | Cache layout for RoPE with KV cache | decide at M4 |
