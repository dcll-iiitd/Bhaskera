<div align="center">

<img src="docs/assets/bhaskera-banner.webp" alt="Bhaskera — the Sun radiating into networks of GPU servers" width="100%">

# Bhaskera

**Distributed fine-tuning for dense and Mixture-of-Experts LLMs in plain PyTorch**

*From 64k-token packed SFT to vLLM serving — one YAML file, no model-specific code.*

[![Tests](https://github.com/dcll-iiitd/Bhaskera/actions/workflows/tests.yml/badge.svg)](https://github.com/dcll-iiitd/Bhaskera/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
[![Version](https://img.shields.io/badge/version-3.0.0-informational)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-FSDP2%20%7C%20DDP-EE4C2C?logo=pytorch&logoColor=white)](docs/GUIDE.md)
[![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20transformers-5.x-FFD21E)](docs/GUIDE.md#dependencies-and-validated-versions)
[![vLLM](https://img.shields.io/badge/vLLM-serving%20%26%20weight%20sync-30A2FF)](docs/GUIDE.md#export-serving-and-rl-weight-sync)
[![Benchmarked on](https://img.shields.io/badge/benchmarked%20on-NVIDIA%20H100-76B900?logo=nvidia&logoColor=white)](docs/BENCHMARKS.md)

[Installation](#installation) · [Quick start](#quick-start) · [Models](#supported-models) · [Performance](#performance) · [Docs](#documentation) · [Changelog](CHANGELOG.md)

<br>

<table><tr><td align="center">

**सं गच्छध्वं सं वदध्वं सं वो मनांसि जानताम् ।<br>देवा भागं यथा पूर्वे संजानाना उपासते ॥**

<sub><i>saṃ gacchadhvaṃ saṃ vadadhvaṃ saṃ vo manāṃsi jānatām ·<br>devā bhāgaṃ yathā pūrve saṃjānānā upāsate</i></sub>

“Move together, speak together, let your minds be in accord —<br>as the gods of old, in harmony, each took their share.”

<sub>— Ṛgveda 10.191.2 · भास्कर (Bhāskara), “maker of light”, is a Sanskrit name for the Sun.</sub>

</td></tr></table>

</div>

---

## Overview

Bhaskera is a training framework for supervised fine-tuning and continual pre-training of causal language models on one GPU, one node or many nodes. It builds on PyTorch FSDP2 / DDP, Hugging Face `transformers` 5 and PEFT, Ray, FlashAttention and vLLM — no DeepSpeed or Megatron dependency.

Bhaskera reads a loaded model's **structure** — decoder layers, expert containers, routers, attention entry points — and turns on fast paths only after **verifying them numerically** against the model's own forward pass. No code path checks a model name, so Llama, Qwen, Gemma, OLMoE and remote-code MoE models such as Param2 and Sarvam all run through the same code, and new architectures usually need no changes.

## What's new in 3.0

- **Grouped-GEMM MoE experts** for models whose experts run as Python loops — 4.0–4.5× faster training on the remote-code MoE models we measured, verified block by block.
- **Padding-free long-context packing** with FlashAttention varlen and a startup proof of document isolation — full fine-tuning of 8B models at 64k tokens per GPU.
- **transformers 5** support, including remote code written for transformers 4.
- **vLLM-first inference** with an HF fallback, and **weight sync into a running vLLM engine** — the groundwork for RL fine-tuning.
- **A one-command installer** for workstations, cloud VMs, Ray clusters and SLURM.

See the [changelog](CHANGELOG.md) for everything, including breaking changes.

## Key features

<table>
<tr>
<td width="50%" valign="top">

**⚡ Fast MoE, verified, not assumed**<br>
Per-expert loops are replaced by grouped GEMM (`torch._grouped_mm`) block by block, only after the inferred routing plan — top-k, scaling, shared experts — reproduces the block's own output. Stacked-expert models use transformers 5's kernels. fp32 routers stay fp32 under FSDP2.

</td>
<td width="50%" valign="top">

**📏 Long context without padding**<br>
Packed conversations train as FlashAttention varlen rows with per-document `cu_seqlens`. At startup Bhaskera checks that the gradient from one packed document to another is **exactly zero**. A fused linear + cross-entropy head never materialises `[tokens × vocab]` logits.

</td>
</tr>
<tr>
<td valign="top">

**🔁 Training and serving share the same tensors**<br>
`bhaskera.serving` streams the live model (FSDP2, DDP, LoRA) as the original checkpoint's tensors — LoRA merged, experts un-fused, names and dtypes restored — to a servable directory for `vllm serve`, or straight into a running vLLM engine.

</td>
<td valign="top">

**🧩 One structural pass drives everything**<br>
`introspect.py` decides FSDP units, activation checkpointing, LoRA targets, router freezing and the MoE auxiliary loss from the model's structure. Remote code written for transformers 4 loads on 5 through generic compatibility tables.

</td>
</tr>
</table>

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

Check the install with `pytest src/bhaskera/tests src/bhaskera/inference/tests -q` (CPU, ~10 s). FlashAttention builds, CUDA-toolkit matching, multi-machine and SLURM setups: [installation guide](docs/GUIDE.md#installation).

## Quick start

Every run is one YAML file. Tokenise once, then train.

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

### Long-context SFT

```yaml
data:
  name: local
  format: chatml
  train_path: data/long_documents.jsonl
  seq_len: 65536                  # tokens per GPU; documents are packed but never attend to each other
  pack_sequences: true
```

<p align="center"><img src="docs/assets/packing.svg" alt="Padded batches waste compute on padding; Bhaskera packs whole conversations into rows and keeps them isolated" width="92%"></p>

The log confirms `Packing: padding-free varlen flash-attention verified (mode=…)`. If a model cannot isolate packed documents, the run stops instead of silently training across them.

### LoRA on a Mixture-of-Experts model

```yaml
model:
  name: bharatgenai/Param2-17B-A2.4B-Thinking
  trust_remote_code: true
lora:
  enabled: true
  r: 16
  alpha: 32
  target_modules: ["auto"]        # attention + dense / shared MLPs; experts only with include_experts: true
  freeze_router: true
moe:
  expert_backend: auto            # grouped GEMM where verified, the model's own forward elsewhere
  aux_loss_weight: 0.01
```

<p align="center"><img src="docs/assets/moe-dispatch.svg" alt="Tokens are sorted by their expert once and run as one grouped GEMM instead of a loop over experts" width="92%"></p>

Models whose experts are separate modules run in a Python loop over experts; Bhaskera sorts the tokens by expert once and runs one grouped GEMM per projection — after checking that the result matches the block's own output.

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

## Supported models

Any causal LM that loads with `AutoModelForCausalLM` — from the Hub or a local path, including `trust_remote_code` models — is handled structurally. These were validated end to end in this release (training, packed-document isolation, export, vLLM serving):

| Model | Type | Total parameters | Experts | MoE path |
|---|---|---:|---|---|
| [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | dense | 8.0 B | — | — |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | dense | 8.2 B | — | — |
| [Gemma-2-9B-it](https://huggingface.co/google/gemma-2-9b-it) | dense, sliding-window attention | 9.2 B | — | — |
| [OLMoE-1B-7B](https://huggingface.co/allenai/OLMoE-1B-7B-0924) | MoE | 6.9 B | 64, top-8 | transformers 5 grouped experts |
| [Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B) | MoE + shared expert | 14.3 B | 60, top-4 | transformers 5 grouped experts |
| [Param2-17B-A2.4B](https://huggingface.co/bharatgenai/Param2-17B-A2.4B-Thinking) | MoE, remote code | 17.2 B | 64, top-6, 2 shared | Bhaskera grouped GEMM |
| [Sarvam-30B](https://huggingface.co/sarvamai/sarvam-30b) | MoE, remote code, fp32 router | 32.2 B | 128, top-6, 1 shared | Bhaskera grouped GEMM |

<details>
<summary><b>Feature matrix</b> — ✅ validated on GPUs in this release · ☑️ supported, not re-validated in this release · 🧪 experimental · 🔜 planned</summary>

| Area | |
|---|---|
| **Training modes** | ✅ Full fine-tuning · ✅ LoRA (MoE-aware targets, frozen routers) · ✅ SFT with assistant-only labels from the chat template · ✅ Packed long-context SFT · ✅ QLoRA (NF4, DDP) · ☑️ Continual pre-training |
| **Parallelism** | ✅ FSDP2 `FULL_SHARD` · ☑️ FSDP2 `SHARD_GRAD_OP` · ✅ DDP · ✅ single node (Ray Train, one worker per GPU) · ✅ multi-node Ray cluster · ☑️ SLURM (`scripts/submit.sh`) · 🔜 hybrid sharding (HSDP) · 🔜 context parallelism (Ulysses) |
| **Kernels** | ✅ FlashAttention 2 varlen, document-isolated · ✅ grouped-GEMM MoE · ✅ fused linear + cross-entropy · ☑️ Liger Kernel · ✅ SDPA / eager fallbacks |
| **Optimizers** | ✅ fused AdamW · ✅ any `torch.optim` class · ✅ Muon, AdEMAMix, Adan, Lion · 🧪 GaLore |
| **Data** | ✅ Parquet tokenisation cache (Ray Data) · ✅ ChatML / Alpaca / ShareGPT + custom formats · ✅ UltraChat, local JSONL / JSON / Parquet · ☑️ OpenAssistant, RedPajama sample |
| **Checkpoints** | ✅ sharded DCP with an atomic completion marker · ☑️ resume with the exact data position · ✅ export to a servable HF directory |
| **Serving & RL** | ✅ `vllm serve` on exports · ✅ weight sync into a running vLLM engine · ✅ `bhaskera-infer` (vLLM, HF fallback) · 🔜 RL trainer |
| **Evaluation** | ☑️ validation loss / perplexity / token accuracy · ☑️ HellaSwag, ARC-Easy, ARC-Challenge |
| **Observability** | ✅ loss, grad-norm, real-token tok/s, padding, peak memory · ✅ Ray Train metrics · ✅ MLflow · ☑️ W&B, Ray Dashboard / Prometheus, NVML telemetry |

</details>

## Performance

> **Hardware:** NVIDIA **H100 80GB HBM3 (SXM5, Hopper)**, 8 GPUs per node connected by NVLink, BF16. These numbers describe the H100 family only; other GPUs will differ.

**tok/s** counts real tokens (no padding) summed over all GPUs; memory is the peak allocated per GPU. Medians after 5 warm-up steps — ranges, methodology and the exact configs are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

**Long-context SFT** · LongAlign-10k, packed, FSDP2, 1 node × 8 H100

| Model | Fine-tuning | Context length | tok/s | tok/s per GPU | Peak memory / GPU |
|---|---|---:|---:|---:|---:|
| Llama-3.1-8B-Instruct | full | 65,536 | 28,062 | 3,508 | 42.2 GiB |
| Llama-3.1-8B-Instruct | full | 32,768 | 37,260 | 4,657 | 26.3 GiB |
| Qwen3-8B | full | 32,768 | 33,818 | 4,227 | 27.9 GiB |
| Gemma-2-9B-it | full | 8,192 (model max) | 30,325 | 3,791 | 42.5 GiB |
| Sarvam-30B (MoE) | LoRA | 32,768 | 56,628 | 7,078 | 30.0 GiB |

**Short-context SFT** · UltraChat 200k, packed, context 2,048, FSDP2 (OLMoE LoRA: DDP), 1 node × 8 H100

| Model | Fine-tuning | tok/s | tok/s per GPU | Peak memory / GPU |
|---|---|---:|---:|---:|
| OLMoE-1B-7B (MoE) | full | 128,265 | 16,033 | 12.4 GiB |
| OLMoE-1B-7B (MoE) | LoRA, DDP | 166,838 | 20,855 | 15.6 GiB |
| Qwen1.5-MoE-A2.7B | LoRA | 88,466 | 11,058 | 9.6 GiB |
| Param2-17B-A2.4B (MoE) | LoRA | 81,851 | 10,231 | 10.2 GiB |
| Sarvam-30B (MoE) | LoRA | 56,199 | 7,025 | 20.5 GiB |
| Llama-3.1-8B-Instruct | full | 52,974 | 6,622 | 14.4 GiB |
| Qwen3-8B | full | 47,103 | 5,888 | 15.1 GiB |
| Gemma-2-9B-it | full | 35,514 | 4,439 | 42.5 GiB |

**MoE fast path** · same model, data and settings; only the expert implementation differs (1 node × 8 H100)

| Model | Context length | Model's own expert loop | Bhaskera grouped GEMM | Speed-up |
|---|---:|---:|---:|---:|
| Param2-17B-A2.4B, LoRA | 2,048 (unpacked) | 13,361 tok/s | 53,842 tok/s | **4.0×** |
| Sarvam-30B, LoRA | 32,768 (packed) | 12,592 tok/s | 56,628 tok/s | **4.5×** |

**Multi-node** · LongAlign-10k, 32k packed, Llama-3.1-8B-Instruct full fine-tuning, FSDP2, NCCL over AWS EFA (RDMA)

| Setup | GPUs | tok/s | tok/s per GPU | Peak memory / GPU |
|---|---:|---:|---:|---:|
| 1 node | 8 × H100 | 37,260 | 4,657 | 26.3 GiB |
| 2 nodes | 12 × H100 (8 + 4) | 52,289 | 4,357 | 24.4 GiB |

94% of the single-node per-GPU throughput across two nodes. Measured on a shared cluster: the second node's other four GPUs were running unrelated jobs during the run.

## How it works

<p align="center"><img src="docs/assets/hero.svg" alt="Data → Train → Export → Serve, with trained weights flowing back into vLLM" width="100%"></p>

```mermaid
flowchart LR
    subgraph Data
        A[HF Hub / JSONL / Parquet] --> B[bhaskera-tokenize<br/>chat template · packing]
        B --> C[(Parquet cache)]
    end
    subgraph Train["bhaskera-train · Ray Train, one worker per GPU"]
        D[load model<br/>transformers 5] --> E[introspect<br/>layers · experts · routers]
        E --> F[verified fast paths<br/>grouped-GEMM MoE · fused CE]
        F --> G[LoRA / QLoRA]
        G --> H[FSDP2 / DDP<br/>activation checkpointing]
        H --> I[training loop<br/>varlen packing · aux loss]
    end
    C --> I
    I --> J[(DCP checkpoints)]
    I --> K[bhaskera.serving<br/>original HF tensors]
    J --> L[bhaskera-export]
    L --> M[vllm serve]
    K -->|weight sync| N[running vLLM engine]
    L --> O[bhaskera-infer<br/>vLLM · HF fallback]
```

## Documentation

| | |
|---|---|
| [User guide](docs/GUIDE.md) | installation, CLIs, configuration, workflows (SFT, long context, CPT, QLoRA, evaluation), MoE, export / serving / weight sync, inference, multi-node and SLURM, extending |
| [Benchmarks](docs/BENCHMARKS.md) | every measured number with ranges, methodology, correctness checks, reproduction |
| [Architecture](docs/ARCHITECTURE.md) | design reference: process model, module internals, design decisions, extension recipes |
| [Code flow](docs/CODE_FLOW.md) | call-level walkthrough of a training run |
| [Config reference](configs/README.md) | every config key; example and benchmark configs |
| [Changelog](CHANGELOG.md) | release notes, including breaking changes |

## Roadmap

- **RL fine-tuning** — rollouts on vLLM, rewards and policy optimisation, built on the weight sync that ships in 3.0.
- **Context parallelism** (Ulysses-style) for single documents larger than one GPU's memory.
- **Hybrid sharding** (HSDP) for large multi-node FSDP2 jobs.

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
