<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img alt="Bhaskera (भास्कर, “maker of light”) — the Sun radiating into networks of GPU servers" src="docs/assets/banner-light.svg" width="100%">
</picture>

### Distributed fine-tuning for dense and Mixture-of-Experts LLMs, in plain PyTorch

*Long-context packing, verified MoE kernels and vLLM weight sync — one YAML file, no model-specific code.*

[![Tests](https://github.com/dcll-iiitd/Bhaskera/actions/workflows/tests.yml/badge.svg)](https://github.com/dcll-iiitd/Bhaskera/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-e3a72b?labelColor=0a2342)](LICENSE)
[![Version](https://img.shields.io/badge/version-3.0.0-e3a72b?labelColor=0a2342)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.11%2B-0a6cb5?labelColor=0a2342&logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-FSDP2%20%7C%20DDP-0a6cb5?labelColor=0a2342&logo=pytorch&logoColor=white)](docs/GUIDE.md)
[![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20transformers-5.x-0a6cb5?labelColor=0a2342)](docs/GUIDE.md#dependencies-and-validated-versions)
[![vLLM](https://img.shields.io/badge/vLLM-serving%20%26%20weight%20sync-0a6cb5?labelColor=0a2342)](docs/GUIDE.md#export-serving-and-rl-weight-sync)
[![Benchmarked on](https://img.shields.io/badge/benchmarked%20on-NVIDIA%20H100-0a6cb5?labelColor=0a2342&logo=nvidia&logoColor=white)](docs/BENCHMARKS.md)

[Installation](#installation) · [Quick start](#quick-start) · [Performance](#performance) · [Models](#supported-models) · [Docs](#documentation) · [Changelog](CHANGELOG.md)

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/verse-dark.svg">
  <img alt="सं गच्छध्वं सं वदध्वं सं वो मनांसि जानताम् । देवा भागं यथा पूर्वे संजानाना उपासते ॥ — saṃ gacchadhvaṃ saṃ vadadhvaṃ saṃ vo manāṃsi jānatām · devā bhāgaṃ yathā pūrve saṃjānānā upāsate — “Move together, speak together, let your minds be in accord — as the gods of old, in harmony, each took their share.” — — Ṛgveda 10.191.2 · भास्कर (Bhāskara), “maker of light”, is a Sanskrit name for the Sun." src="docs/assets/verse-light.svg" width="100%">
</picture>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/stats-dark.svg">
  <img alt="7.4× faster MoE full fine-tuning grouped GEMM vs. the model's own expert loop · Sarvam-30B; 64k tokens per GPU full fine-tuning, Llama-3.1-8B 42.2 GiB on an 80 GB H100; 166,838 tokens / s on one node OLMoE-1B-7B LoRA 8× H100, real tokens only; 0 model-specific code paths 8 architectures, dense and MoE, one structural code path" src="docs/assets/stats-light.svg" width="100%">
</picture>

<sub>Every number above is the median of a logged run on 8× NVIDIA H100 80GB — see <a href="docs/BENCHMARKS.md">docs/BENCHMARKS.md</a> for ranges, methodology and the exact configs.</sub>

</div>

<div align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/divider-dark.svg"><img src="docs/assets/divider-light.svg" alt="" width="100%"></picture></div>

## Overview

Bhaskera trains causal language models — supervised fine-tuning, LoRA / QLoRA and continual pre-training — on one GPU, one node or many nodes. It is built on PyTorch FSDP2 / DDP, Hugging Face `transformers` 5 and PEFT, Ray, FlashAttention and vLLM, with no DeepSpeed or Megatron dependency.

Bhaskera reads a loaded model's **structure** — decoder layers, expert containers, routers, attention entry points — and turns on a fast path only after **verifying it numerically** against the model's own forward pass. No code path checks a model name: Llama, Qwen, Gemma, OLMoE and remote-code MoE models such as Param2 and Sarvam all run through the same code, and a new architecture usually needs no changes.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <img alt="Data → Train → Export → Serve, with trained weights flowing back into a running vLLM engine" src="docs/assets/hero-light.svg" width="100%">
</picture>
</p>

## What's new in 3.0

- **Grouped-GEMM MoE experts** for models whose experts run as a Python loop: **2.3–7.4× faster** training on the remote-code MoE models we measured, from 2k to 64k tokens of context (LoRA, full fine-tuning and continual pre-training), each block verified before it is replaced.
- **Padding-free long-context packing** with FlashAttention varlen and a startup proof of document isolation: full fine-tuning of an 8B model at 64k tokens per GPU.
- **transformers 5**, including remote code written for transformers 4.
- **vLLM-first inference** with an HF fallback, and **weight sync into a running vLLM engine** — the groundwork for RL fine-tuning.
- **Checkpoint export** to Hugging Face format (merged model, LoRA adapter, or both) and a one-command installer for workstations, cloud VMs, Ray clusters and SLURM.

**Since 3.0 (unreleased):** every FSDP2 variant (`SHARD_GRAD_OP`, hybrid sharding, CPU offload) validated against `FULL_SHARD` on four models; hybrid state-space / latent-MoE models (EKA-1: Mamba-2 + latent MoE + MLA); graceful stop with exact resume (SIGTERM / SIGUSR1 / `STOP` file, exit code 75 for requeue); loading-time checks that refuse non-finite or untrainable weights; and fixes for resume, DDP with unused parameters, the post-evaluation data order and per-rank weight initialisation under FSDP.

Everything, including breaking changes and the bugs fixed on the way, is in the [changelog](CHANGELOG.md).

## Key features

<table>
<tr>
<td width="50%" valign="top">

### ⚡ Fast MoE — verified, not assumed
Per-expert loops are replaced block by block with grouped GEMM (`torch._grouped_mm`), only after the inferred routing plan — top-k, scaling, shared experts — reproduces the block's own output. Stacked-expert models use transformers 5's own grouped kernels. Routers the checkpoint keeps in fp32 stay fp32 under FSDP2, so training routes like the inference engine.

</td>
<td width="50%" valign="top">

### 📏 Long context without padding
Packed conversations train as FlashAttention varlen rows with per-document `cu_seqlens`; at startup Bhaskera checks that the gradient from one packed document to another is **exactly zero**. A fused linear + cross-entropy head never materialises `[tokens × vocab]` logits — without it, every 32k dense run we measured runs out of memory.

</td>
</tr>
<tr>
<td valign="top">

### 🔁 Training and serving share the same tensors
`bhaskera.serving` streams the live model — FSDP2, DDP or LoRA — as the original checkpoint's tensors: LoRA merged, experts un-fused, names and dtypes restored. Write a directory for `vllm serve`, or push straight into a running vLLM engine.

</td>
<td valign="top">

### 🧩 One structural pass drives everything
`introspect.py` decides FSDP units, activation checkpointing, LoRA targets, router freezing and the MoE auxiliary loss from the model's structure. Optional kernels are chosen the same way: Liger Kernel is applied only where it measurably helps (`use_liger_kernel: auto`).

</td>
</tr>
</table>

<div align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/divider-dark.svg"><img src="docs/assets/divider-light.svg" alt="" width="100%"></picture></div>

## Performance

> **Hardware:** NVIDIA **H100 80GB HBM3 (SXM5, Hopper)**, 8 GPUs per node connected by NVLink, BF16. These numbers describe the H100 family only; other GPUs will differ.

**tok/s** counts real tokens (no padding) summed over all GPUs; memory is the peak allocated per GPU. Medians after 5 warm-up steps; ranges, methodology and the exact configs are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### MoE: per-expert loop vs. grouped GEMM

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart-moe-dark.svg">
  <img alt="Bar chart: per-expert loop vs. grouped GEMM throughput for Qwen3-30B-A3B, Sarvam-30B and Param2-17B" src="docs/assets/chart-moe-light.svg" width="100%">
</picture>

Same model, data and settings; only the expert implementation differs. Where a pair saw the same batches in the same order (most pairs; e.g. Param2 full fine-tuning at 2k and 32k, both CPT runs, Sarvam at 32k), the loss matches step by step to BF16 rounding, so the speed-up does not change what is trained. The gain is largest at short context; at 32k–64k attention takes a growing share of each step, and the grouped path also lowers peak memory.

| Model | Setup | Context | Model's own expert loop | Grouped GEMM | Speed-up | Peak memory |
|---|---|---:|---:|---:|---:|---:|
| Sarvam-30B | full fine-tuning | 2,048 (packed) | 5,128 tok/s | 37,916 tok/s | **7.4×** | 51.6 GiB |
| Sarvam-30B | continual pre-training | 2,048 | 5,601 tok/s | 40,290 tok/s | **7.2×** | 51.6 GiB |
| Sarvam-30B | LoRA r=16 | 32,768 (packed) | 12,592 tok/s | 56,628 tok/s | **4.5×** | 36.7 → 30.0 GiB |
| Sarvam-30B | full fine-tuning | 32,768 (packed) | 11,192 tok/s | 51,881 tok/s | **4.6×** | 64.5 → 56.8 GiB |
| Sarvam-30B | LoRA r=16 | 65,536 (packed) | 13,387 tok/s | 41,597 tok/s | **3.1×** | 56.8 → 46.3 GiB |
| Param2-17B-A2.4B | full fine-tuning | 2,048 (packed) | 15,321 tok/s | 66,351 tok/s | **4.3×** | 25.9 GiB |
| Param2-17B-A2.4B | full fine-tuning | 32,768 (packed) | 34,283 tok/s | 78,455 tok/s | **2.3×** | 33.4 → 31.6 GiB |
| Param2-17B-A2.4B | continual pre-training | 2,048 | 18,027 tok/s | 74,701 tok/s | **4.1×** | 25.9 GiB |
| Param2-17B-A2.4B | LoRA r=16 | 2,048 | 13,361 tok/s | 53,842 tok/s | **4.0×** | 10.5 → 10.2 GiB |
| Qwen3-30B-A3B | full fine-tuning | 2,048 (packed) | 2,777 tok/s | 37,475 tok/s | **13.5×** ¹ | 38.3 → 37.0 GiB |

<sub>¹ Qwen3-30B-A3B's experts are stacked tensors in transformers 5, so its grouped path is transformers' own `grouped_mm` kernel (the default); the baseline is transformers' eager per-expert loop. Param2 and Sarvam ship per-expert modules, which Bhaskera fuses.</sub>

### Training throughput at 2,048 tokens

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart-short-dark.svg">
  <img alt="Bar chart: training throughput at 2,048 tokens per model" src="docs/assets/chart-short-light.svg" width="100%">
</picture>

UltraChat 200k, conversations packed into 2,048-token rows, FSDP2 (OLMoE LoRA: DDP), 1 node × 8 H100.

| Model | Fine-tuning | tok/s | tok/s per GPU | Peak memory / GPU |
|---|---|---:|---:|---:|
| OLMoE-1B-7B (MoE) | LoRA, DDP | 166,838 | 20,855 | 15.6 GiB |
| OLMoE-1B-7B (MoE) | full | 128,265 | 16,033 | 12.4 GiB |
| Qwen1.5-MoE-A2.7B | LoRA | 88,466 | 11,058 | 9.6 GiB |
| Param2-17B-A2.4B (MoE) | LoRA | 81,851 | 10,231 | 10.2 GiB |
| Param2-17B-A2.4B (MoE) | full | 66,351 | 8,294 | 25.9 GiB |
| Sarvam-30B (MoE) | LoRA | 56,199 | 7,025 | 20.5 GiB |
| Llama-3.1-8B-Instruct | full | 52,974 | 6,622 | 14.4 GiB |
| Qwen3-8B | full | 47,103 | 5,888 | 15.1 GiB |
| Sarvam-30B (MoE) | full | 37,916 | 4,740 | 51.6 GiB |
| Qwen3-30B-A3B (MoE) | full | 37,475 | 4,684 | 37.0 GiB |
| Gemma-2-9B-it | full | 35,514 | 4,439 | 42.5 GiB |

### Long-context training

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart-long-dark.svg">
  <img alt="Bar chart: long-context training throughput per model, with context length and peak memory" src="docs/assets/chart-long-light.svg" width="100%">
</picture>

LongAlign-10k, packed, FSDP2, 1 node × 8 H100.

| Model | Fine-tuning | Context length | tok/s | tok/s per GPU | Peak memory / GPU |
|---|---|---:|---:|---:|---:|
| Llama-3.1-8B-Instruct | full | 65,536 | 28,062 | 3,508 | 42.2 GiB |
| Llama-3.1-8B-Instruct | full | 32,768 | 37,260 | 4,657 | 26.3 GiB |
| Qwen3-8B | full | 32,768 | 33,818 | 4,227 | 27.9 GiB |
| Gemma-2-9B-it | full | 8,192 (model max) | 30,325 | 3,791 | 42.5 GiB |
| Param2-17B-A2.4B (MoE) | full | 32,768 (model max) | 78,455 | 9,807 | 31.6 GiB |
| Sarvam-30B (MoE) | LoRA | 32,768 | 56,628 | 7,078 | 30.0 GiB |
| Sarvam-30B (MoE) | full | 32,768 | 51,881 | 6,485 | 56.8 GiB |
| Sarvam-30B (MoE) | LoRA | 65,536 | 41,597 | 5,200 | 46.3 GiB |

### Hybrid Mamba / latent-MoE: EKA-1

[soketlabs/EKA-1](https://huggingface.co/soketlabs/EKA-1): 26.3B total / ~3.6B active parameters, 52 layers of Mamba-2, latent MoE (128 routed experts, top-6, plus 2 shared) and MLA attention, shipped as remote code. No code path names the model; it runs through the generic paths (grouped-GEMM latent experts verified per block, inference-only routers adapted for training, RoPE buffers rebuilt from the model's own constructor). 1 node × H100, FSDP2 `FULL_SHARD` unless noted.

| Fine-tuning | GPUs | Context | tok/s | tok/s per GPU | Padding | Peak memory / GPU |
|---|---:|---:|---:|---:|---:|---:|
| LoRA r=16, DDP | 7 | 2,048 | 19,910 | 2,844 | 40% | 61.6 GiB |
| LoRA r=16 | 8 | 2,048 | 10,872 | 1,359 | 38% | 13.3 GiB |
| LoRA r=16, `SHARD_GRAD_OP` | 8 | 2,048 | 10,934 | 1,367 | 38% | 56.0 GiB |
| full | 8 | 2,048 | 8,140 | 1,018 | 40% | 34.3 GiB |
| LoRA r=16, continual pre-training | 7 | 8,192 | 50,941 | 7,277 | 0% | 16.8 GiB |
| LoRA r=16, continual pre-training | 7 | 32,768 | 57,441 | 8,206 | 0% | 26.3 GiB |
| LoRA r=16, continual pre-training | 8 | 65,536 | 51,448 | 6,431 | 0% | 39.4 GiB |

SFT: UltraChat 200k (first 2,000 conversations), batch 1 × accumulation 4 per GPU. Mamba layers carry state from token to token, so packed documents cannot be isolated: Bhaskera refuses `pack_sequences` for this model, and SFT rows are padded (padding is excluded from tok/s). Continual pre-training joins the same text into full chunks with no padding, which is why it runs 5–7× faster per GPU. With LoRA the bf16 base fits on every GPU, so DDP avoids FSDP's per-layer all-gathers and is 2.1× faster per GPU, at 4.6× the memory. Per-step loss under every FSDP2 variant and resume results are in [docs/RELEASE_VALIDATION.md](docs/RELEASE_VALIDATION.md).

### Multi-node

LongAlign-10k, 32k packed, Llama-3.1-8B-Instruct full fine-tuning, FSDP2, NCCL over AWS EFA (RDMA).

| Setup | GPUs | tok/s | tok/s per GPU | Peak memory / GPU |
|---|---:|---:|---:|---:|
| 1 node | 8 × H100 | 37,260 | 4,657 | 26.3 GiB |
| 2 nodes | 12 × H100 (8 + 4) | 52,289 | 4,357 | 24.4 GiB |

94% of the single-node per-GPU throughput across two nodes, measured on a shared cluster (the second node's other four GPUs were running unrelated jobs).

### Liger Kernel

`model.use_liger_kernel: auto` (the default) applies [Liger Kernel](https://github.com/linkedin/Liger-Kernel) only where Bhaskera's fused linear-CE head cannot be used. Measured on the same settings as above:

| Model | Without Liger | With Liger | Peak memory | `auto` picks |
|---|---:|---:|---:|---|
| Gemma-2-9B-it (soft-capped logits) | 35,556 tok/s | 43,845 tok/s (+23%) | 42.5 → 15.2 GiB | Liger |
| Llama-3.1-8B-Instruct | 53,613 tok/s | 45,207 tok/s (−16%) | 14.4 → 13.6 GiB | fused CE |
| Qwen3-8B | 47,644 tok/s | 44,811 tok/s (−6%) | 15.1 → 14.4 GiB | fused CE |
| Qwen3-30B-A3B (MoE) | 37,475 tok/s | 31,665 tok/s (−16%) | 37.0 → 36.8 GiB | fused CE |

<div align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/divider-dark.svg"><img src="docs/assets/divider-light.svg" alt="" width="100%"></picture></div>

## Installation

Bhaskera runs on Linux with NVIDIA GPUs; CPU-only installs work for development and tests. No SLURM, Spack or module system is required.

**One command** — detects CUDA, creates `./.venv`, installs vLLM, Bhaskera and FlashAttention:

```bash
git clone https://github.com/dcll-iiitd/Bhaskera.git
cd Bhaskera
bash setup.sh                  # options: --cpu  --no-flash-attn  --no-vllm  --dev  --help
source .venv/bin/activate
```

**Manual (pip):**

```bash
pip install vllm                               # first: it pins the CUDA torch build Bhaskera trains on
pip install -e ".[mlflow,dev]"
pip install flash-attn --no-build-isolation    # optional
```

Check the install with `pytest src/bhaskera/tests src/bhaskera/inference/tests -q` (CPU, about a minute). FlashAttention builds, CUDA-toolkit matching, multi-machine and SLURM setups: [installation guide](docs/GUIDE.md#installation).

## Quick start

Every run is one YAML file. Tokenise once, then train. Minimal, tested configs for each task are in [`configs/examples/`](configs/examples/); [`configs/reference.yaml`](configs/reference.yaml) lists every key with its default.

### Supervised fine-tuning

```yaml
# sft.yaml
model:
  name: Qwen/Qwen3-8B
  attn_impl: flash_attention_2
data:
  name: ultrachat                 # or `local` with train_path: my_data.jsonl
  format: chatml                  # assistant-only labels from the model's chat template
  seq_len: 4096
  pack_sequences: true
  cache_dir: data/cache
training:
  batch_size: 1
  lr: 1.0e-5
  max_steps: 2000
  distributed:
    strategy: fsdp
    fsdp: {activation_checkpointing: true}
checkpoint:
  enabled: true
  save_dir: checkpoints/qwen3-sft
  export_hf: true                 # also write a servable HF directory at the end
```

```bash
bhaskera-tokenize --config sft.yaml --split train      # prints the tokenized_path to add under data:
bhaskera-train    --config sft.yaml --num-workers 8    # one worker per GPU; Ray starts automatically
```

Interrupted runs resume from the newest complete checkpoint in `save_dir` — weights, optimizer state and data position — when started again with the same config.

### Long-context SFT

```yaml
data:
  name: local
  format: chatml
  train_path: data/long_documents.jsonl
  seq_len: 65536                  # tokens per GPU; documents are packed but never attend to each other
  pack_sequences: true
```

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/packing-dark.svg">
  <img alt="Padded batches waste compute on padding; Bhaskera packs whole conversations into rows and keeps them isolated" src="docs/assets/packing-light.svg" width="100%">
</picture>
</p>

The log confirms `Packing: padding-free varlen flash-attention verified (mode=…)`. If a model cannot isolate packed documents, the run stops instead of silently training across them.

### LoRA — set rank, alpha, targets

```yaml
lora:
  enabled: true
  r: 32                           # rank
  alpha: 64                       # update scaled by alpha / r
  dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]   # or ["auto"]
  modules_to_save: []             # e.g. [embed_tokens, lm_head] when adding tokens
```

Every LoRA and optimizer hyperparameter, annotated: [`configs/examples/lora_hyperparameters.yaml`](configs/examples/lora_hyperparameters.yaml).

### LoRA on a Mixture-of-Experts model

```yaml
model:
  name: bharatgenai/Param2-17B-A2.4B-Thinking
  trust_remote_code: true
lora:
  enabled: true
  target_modules: ["auto"]        # attention + dense / shared MLPs; experts only with include_experts: true
  freeze_router: true
moe:
  expert_backend: auto            # grouped GEMM where verified, the model's own forward elsewhere
  aux_loss_weight: 0.01
```

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/moe-dispatch-dark.svg">
  <img alt="Tokens are sorted by their expert once and run as one grouped GEMM instead of a loop over experts" src="docs/assets/moe-dispatch-light.svg" width="100%">
</picture>
</p>

### Convert checkpoints to Hugging Face format and serve

```bash
bhaskera-export --config sft.yaml --latest --out export/qwen3-sft   # or --checkpoint <dir>, or --all
vllm serve export/qwen3-sft                                          # also loads with from_pretrained / pushes to the Hub
```

Runs on CPU. For LoRA runs, `--lora merged` (default) writes a standalone model, `--lora adapter` just the PEFT adapter, `--lora both` both.

### Generate from Python

```python
from bhaskera.config import load_config
from bhaskera.inference import InferenceEngine

engine = InferenceEngine(load_config("configs/examples/inference.yaml"), model_name="export/qwen3-sft")
for g in engine.generate(["Explain attention in two sentences."], max_new_tokens=128):
    print(g.text)              # g.reasoning holds the think block of reasoning models
```

The engine runs on vLLM when it is installed and a GPU is present, and on Hugging Face `generate()` otherwise.

### Push trained weights into a running vLLM engine

```python
from bhaskera.serving import iter_hf_weights

# Inside the training job, on every rank (FSDP gathers one tensor at a time):
for name, tensor in iter_hf_weights(model, only_changed=True):   # LoRA merged, original HF names
    ...  # rank 0 sends (name, tensor) to vLLM, e.g. model_runner.model.load_weights([(name, tensor)])
```

This is the weight path the upcoming RL trainer builds on; `make_vllm_weight_source` adapts it to vLLM's own weight-transfer engines.

More in the [user guide](docs/GUIDE.md): continual pre-training, QLoRA, optimizers, evaluation, multi-node and SLURM.

<div align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/divider-dark.svg"><img src="docs/assets/divider-light.svg" alt="" width="100%"></picture></div>

## Supported models

Any causal LM that loads with `AutoModelForCausalLM` — from the Hub or a local path, including `trust_remote_code` models — is handled structurally. Validated in this release:

| Model | Type | Total parameters | Experts | MoE path | Validated |
|---|---|---:|---|---|---|
| [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | dense | 8.0 B | — | — | train · resume · export · serve |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | dense | 8.2 B | — | — | train · resume · export · serve |
| [Gemma-2-9B-it](https://huggingface.co/google/gemma-2-9b-it) | dense, sliding-window attention | 9.2 B | — | — | train · resume · export · serve |
| [OLMoE-1B-7B](https://huggingface.co/allenai/OLMoE-1B-7B-0924) | MoE | 6.9 B | 64, top-8 | transformers 5 grouped experts | train · resume · export · serve |
| [Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B) | MoE + shared expert | 14.3 B | 60, top-4 | transformers 5 grouped experts | train · resume · export · serve |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) | MoE | 30.5 B | 128, top-8 | transformers 5 grouped experts | train |
| [Param2-17B-A2.4B](https://huggingface.co/bharatgenai/Param2-17B-A2.4B-Thinking) | MoE, remote code | 17.2 B | 64, top-6, 2 shared | Bhaskera grouped GEMM | train · resume · export · serve |
| [Sarvam-30B](https://huggingface.co/sarvamai/sarvam-30b) | MoE, remote code, fp32 router | 32.2 B | 128, top-6, 1 shared | Bhaskera grouped GEMM | train · resume · export · serve |
| [EKA-1](https://huggingface.co/soketlabs/EKA-1) *(unreleased)* | hybrid Mamba-2 / latent MoE / MLA, remote code | 26.3 B | 128, top-6, 2 shared | Bhaskera grouped GEMM (latent) | train (LoRA, full) · resume · graceful stop · export · reload |

<details>
<summary><b>Feature matrix</b> — ✅ validated on GPUs in this release · ☑️ supported, not re-validated in this release · 🧪 experimental · 🔜 planned</summary>

| Area | |
|---|---|
| **Training modes** | ✅ Full fine-tuning · ✅ LoRA (MoE-aware targets, frozen routers) · ✅ SFT with assistant-only labels from the chat template · ✅ Packed long-context SFT · ✅ Continual pre-training · ✅ QLoRA (NF4, DDP) |
| **Parallelism** | ✅ FSDP2 `FULL_SHARD` · ✅ `SHARD_GRAD_OP` · ✅ hybrid sharding (HSDP; one node validated) · ✅ CPU offload · ✅ DDP · ✅ single node (Ray Train, one worker per GPU) · ✅ multi-node Ray cluster · ☑️ SLURM (`scripts/submit.sh`) · 🔜 context parallelism (Ulysses) |
| **Kernels** | ✅ FlashAttention 2 varlen, document-isolated · ✅ grouped-GEMM MoE · ✅ fused linear + cross-entropy · ✅ Liger Kernel (`auto`) · ✅ SDPA / eager fallbacks |
| **Optimizers** | ✅ fused AdamW · ✅ any `torch.optim` class · ✅ Muon, AdEMAMix, Adan, Lion · 🧪 GaLore |
| **Data** | ✅ Parquet tokenisation cache (Ray Data) · ✅ ChatML / Alpaca / ShareGPT + custom formats · ✅ UltraChat, local JSONL / JSON / Parquet · ☑️ OpenAssistant, RedPajama sample |
| **Checkpoints** | ✅ sharded DCP with an atomic completion marker · ✅ resume with the exact data position · ✅ resume across FSDP variants · ✅ graceful stop (signal / `STOP` file → checkpoint, exit 75) · ✅ export to Hugging Face format (merged, adapter, or both) |
| **Serving & RL** | ✅ `vllm serve` on exports · ✅ weight sync into a running vLLM engine · ✅ `bhaskera-infer` (vLLM, HF fallback) · 🔜 RL trainer |
| **Evaluation** | ✅ validation loss / perplexity / token accuracy · ✅ ARC-Easy · ☑️ HellaSwag, ARC-Challenge |
| **Observability** | ✅ loss, grad-norm, real-token tok/s, padding, peak memory · ✅ Ray Train metrics · ✅ MLflow · ☑️ W&B, Ray Dashboard / Prometheus, NVML telemetry |

</details>

<div align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/divider-dark.svg"><img src="docs/assets/divider-light.svg" alt="" width="100%"></picture></div>

## Documentation

| | |
|---|---|
| [User guide](docs/GUIDE.md) | installation, CLIs, configuration, workflows (SFT, long context, CPT, QLoRA, evaluation), MoE, export / serving / weight sync, inference, multi-node and SLURM, extending |
| [Benchmarks](docs/BENCHMARKS.md) | every measured number with ranges, methodology, correctness checks, reproduction |
| [Technical reference](docs/TECHNICAL_REFERENCE.md) | formal specification of the framework: scope, terms, architecture, requirements and their verification, operation, limitations |
| [Release validation](docs/RELEASE_VALIDATION.md) | what was tested for this release, on which hardware and software, and the results |
| [Architecture](docs/ARCHITECTURE.md) | design reference: process model, module internals, design decisions, extension recipes |
| [Code flow](docs/CODE_FLOW.md) | call-level walkthrough of a training run |
| [Config reference](configs/README.md) | every config key; example and benchmark configs |
| [Changelog](CHANGELOG.md) | release notes, including breaking changes |

## Roadmap

- **RL fine-tuning** — rollouts on vLLM, rewards and policy optimisation, built on the weight sync that ships in 3.0.
- **Context parallelism** (Ulysses-style) for single documents larger than one GPU's memory.
- **Multi-node HSDP validation** (implemented; validated on one node so far).

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). The ground rule: no code path may depend on a model name; extend the structural detection or the verified candidate sets instead.

## Citation

```bibtex
@software{bhaskera2026,
  title  = {Bhaskera: Distributed Fine-Tuning for Dense and Mixture-of-Experts LLMs},
  author = {{Bhaskera contributors}},
  year   = {2026},
  url    = {https://github.com/dcll-iiitd/Bhaskera},
  note   = {Version 3.0.0}
}
```

## License

Bhaskera is released under the [Apache License 2.0](LICENSE).

## Acknowledgements

Bhaskera builds on [PyTorch](https://pytorch.org), [Hugging Face transformers](https://github.com/huggingface/transformers) and [PEFT](https://github.com/huggingface/peft), [vLLM](https://github.com/vllm-project/vllm), [Ray](https://github.com/ray-project/ray), [FlashAttention](https://github.com/Dao-AILab/flash-attention) and [Liger Kernel](https://github.com/linkedin/Liger-Kernel).
