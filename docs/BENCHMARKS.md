# Benchmarks

Measured training throughput and memory for Bhaskera on one 8-GPU node, plus the correctness checks behind the serving path. Every number here comes from a logged run of the released code; the configs are in [`configs/benchmarks/`](../configs/benchmarks/).

## Results

> All numbers on this page were measured on **NVIDIA H100 80GB HBM3 (SXM5, Hopper)** GPUs and describe that GPU family only.

All runs: one node, 8× H100 80GB SXM, BF16, FSDP2 `FULL_SHARD` (unless DDP is noted), activation checkpointing per decoder layer, fused linear + cross-entropy head, micro-batch 1 (long context) or 4 (2k), no gradient accumulation.

### Long-context SFT (LongAlign-10k, packed)

| Model | Setup | Context length | tok/s (8 GPUs, median) | range | tok/s per GPU | Peak memory / GPU |
|---|---|---:|---:|---:|---:|---:|
| Llama-3.1-8B-Instruct | full fine-tuning | 65,536 | 28,062 | 24,402 – 35,918 | 3,508 | 42.2 GiB |
| Llama-3.1-8B-Instruct | full fine-tuning | 32,768 | 37,260 | 31,399 – 42,738 | 4,657 | 26.3 GiB |
| Qwen3-8B | full fine-tuning | 32,768 | 33,818 | 26,109 – 37,546 | 4,227 | 27.9 GiB |
| Gemma-2-9B-it | full fine-tuning | 8,192 (model max) | 30,325 | 23,290 – 32,744 | 3,791 | 42.5 GiB |
| Param2-17B-A2.4B (MoE) | full fine-tuning | 32,768 (model max) | 78,455 | 63,481 – 81,702 | 9,807 | 31.6 GiB |
| Sarvam-30B (MoE) | LoRA r=16 | 32,768 | 56,628 | 47,918 – 64,537 | 7,078 | 30.0 GiB |
| Sarvam-30B (MoE) | full fine-tuning | 32,768 | 51,881 | 43,932 – 57,690 | 6,485 | 56.8 GiB |
| Sarvam-30B (MoE) | LoRA r=16 | 65,536 | 41,597 | 33,714 – 50,252 | 5,200 | 46.3 GiB |

- Each 32k / 64k row holds several whole conversations (documents are never split across rows; over-long ones are truncated). Attention is computed per document, so a step's cost depends on its document lengths — hence the range.
- **128k tokens per GPU (Llama-3.1-8B, full fine-tuning) runs out of memory** on 80 GB; memory grows by roughly 16 GB per additional 32k tokens.
- **Without the fused linear + cross-entropy head every 32k dense run runs out of memory** (Llama-3.1-8B, Qwen3-8B): the `[tokens × vocab]` fp32 logits alone need 15–19 GB per GPU.
- Gemma-2-9B is limited to its 8,192-token maximum; its tied 256k-vocabulary embedding dominates memory.

### Short-context SFT (UltraChat 200k, context 2,048)

**Packed** (conversations packed into 2,048-token rows, padding-free varlen attention):

| Model | Setup | Context length | tok/s (8 GPUs, median) | range | tok/s per GPU | Peak memory / GPU |
|---|---|---:|---:|---:|---:|---:|
| OLMoE-1B-7B (MoE) | full fine-tuning | 2,048 | 128,265 | 58,481 – 131,949 | 16,033 | 12.4 GiB |
| OLMoE-1B-7B (MoE) | LoRA r=16, DDP | 2,048 | 166,838 | 65,468 – 173,189 | 20,855 | 15.6 GiB |
| Qwen1.5-MoE-A2.7B | LoRA r=16 | 2,048 | 88,466 | 48,512 – 93,015 | 11,058 | 9.6 GiB |
| Param2-17B-A2.4B (MoE) | LoRA r=16 | 2,048 | 81,851 | 43,086 – 85,335 | 10,231 | 10.2 GiB |
| Sarvam-30B (MoE) | LoRA r=16 | 2,048 | 56,199 | 32,023 – 58,556 | 7,025 | 20.5 GiB |
| Param2-17B-A2.4B (MoE) | full fine-tuning | 2,048 | 66,351 | 41,226 – 69,053 | 8,294 | 25.9 GiB |
| Sarvam-30B (MoE) | full fine-tuning | 2,048 | 37,916 | 27,990 – 39,123 | 4,740 | 51.6 GiB |
| Qwen3-30B-A3B (MoE) | full fine-tuning | 2,048 | 37,475 | 27,550 – 38,840 | 4,684 | 37.0 GiB |
| Llama-3.1-8B-Instruct | full fine-tuning | 2,048 | 52,974 | 34,838 – 55,269 | 6,622 | 14.4 GiB |
| Qwen3-8B | full fine-tuning | 2,048 | 47,103 | 32,312 – 48,522 | 5,888 | 15.1 GiB |
| Gemma-2-9B-it | full fine-tuning | 2,048 | 35,514 | 27,390 – 37,784 | 4,439 | 42.5 GiB |

**Unpacked** (one conversation per row, padded to 2,048 at tokenisation; padding is excluded from tok/s but still runs through every projection and MLP — FlashAttention skips it):

| Model | Setup | Context length | tok/s (8 GPUs, median) | range | tok/s per GPU | padding | Peak memory / GPU |
|---|---|---:|---:|---:|---:|---:|---:|
| OLMoE-1B-7B (MoE) | full fine-tuning | 2,048 | 80,485 | 36,167 – 89,036 | 10,061 | 39% | 12.4 GiB |
| OLMoE-1B-7B (MoE) | LoRA r=16, DDP | 2,048 | 103,510 | 40,024 – 115,553 | 12,939 | 39% | 15.6 GiB |
| Qwen1.5-MoE-A2.7B | LoRA r=16 | 2,048 | 49,750 | 31,729 – 60,041 | 6,219 | 43% | 9.6 GiB |
| Param2-17B-A2.4B (MoE) | LoRA r=16 | 2,048 | 53,842 | 28,559 – 64,821 | 6,730 | 37% | 10.2 GiB |
| Sarvam-30B (MoE) | LoRA r=16 | 2,048 | 33,069 | 20,721 – 39,288 | 4,134 | 44% | 20.4 GiB |
| Llama-3.1-8B-Instruct | full fine-tuning | 2,048 | 32,647 | 21,981 – 35,681 | 4,081 | 42% | 14.4 GiB |
| Qwen3-8B | full fine-tuning | 2,048 | 28,354 | 19,677 – 30,739 | 3,544 | 43% | 15.1 GiB |
| Gemma-2-9B-it | full fine-tuning | 2,048 | 22,015 | 13,405 – 24,680 | 2,752 | 44% | 42.5 GiB |

### MoE fast path: the model's own expert loop vs. grouped GEMM

Same model, data, and settings; only the expert implementation differs (`moe.expert_backend: native` runs the model's own forward). 2k rows: 40 steps, micro-batch 4. Long-context rows (LongAlign-10k, packed, micro-batch 1): 20 steps at 32k, 15 at 64k; the 32k LoRA row is the one in the long-context table.

| Model | Setup | Context length | Native experts (tok/s) | Grouped GEMM (tok/s) | Speed-up | Peak memory native → grouped |
|---|---|---:|---:|---:|---:|---:|
| Sarvam-30B | full fine-tuning | 2,048 (packed) | 5,128 | 37,916 | **7.4×** | 51.6 → 51.6 GiB |
| Sarvam-30B | continual pre-training (FineWeb-Edu) | 2,048 | 5,601 | 40,290 | **7.2×** | 51.6 → 51.6 GiB |
| Sarvam-30B | LoRA r=16 | 32,768 (packed) | 12,592 | 56,628 | **4.5×** | 36.7 → 30.0 GiB |
| Sarvam-30B | full fine-tuning | 32,768 (packed) | 11,192 | 51,881 | **4.6×** | 64.5 → 56.8 GiB |
| Sarvam-30B | LoRA r=16 | 65,536 (packed) | 13,387 | 41,597 | **3.1×** | 56.8 → 46.3 GiB |
| Param2-17B-A2.4B | full fine-tuning | 2,048 (packed) | 15,321 | 66,351 | **4.3×** | 25.7 → 25.9 GiB |
| Param2-17B-A2.4B | full fine-tuning | 32,768 (packed) | 34,283 | 78,455 | **2.3×** | 33.4 → 31.6 GiB |
| Param2-17B-A2.4B | continual pre-training (FineWeb-Edu) | 2,048 | 18,027 | 74,701 | **4.1×** | 25.7 → 25.9 GiB |
| Param2-17B-A2.4B | LoRA r=16 | 2,048 (unpacked) | 13,361 | 53,842 | **4.0×** | 10.5 → 10.2 GiB |
| Qwen3-30B-A3B | full fine-tuning | 2,048 (packed) | 2,777 | 37,475 | **13.5×** | 38.3 → 37.0 GiB |

- Param2 and Sarvam ship per-expert `ModuleList`s; the grouped path is Bhaskera's fused experts (`models/moe_fused.py`). Qwen3-30B-A3B's experts are stacked tensors in transformers 5: its grouped path is transformers' own `grouped_mm` kernel (the default) and its native baseline transformers' eager per-expert loop.
- Where a pair saw the same batches in the same order (Param2 full fine-tuning at 2k and 32k, both CPT runs, Sarvam full fine-tuning at 32k, Sarvam 64k LoRA from step 5), the loss matches step by step to BF16 rounding (Sarvam CPT: identical at all 40 steps).
- The speed-up is largest at short context: at 32k–64k, attention takes a growing share of each step. The grouped path also lowers peak memory at long context (Sarvam 32k full fine-tuning: 64.5 → 56.8 GiB). Other pairs drew batches in a different order (Ray Data shuffling), so only their throughput is comparable.
- Full fine-tuning of Sarvam-30B (32 B parameters) fits on one 8× H100 node with FSDP2 at 51.6 GiB per GPU.

### Liger Kernel

Packed 2k, full fine-tuning, otherwise identical runs; `model.use_liger_kernel` false vs. true. Liger 0.8.5.

| Model | Without Liger (tok/s) | With Liger (tok/s) | Change | Peak memory without → with |
|---|---:|---:|---:|---:|
| Gemma-2-9B-it | 35,556 | 43,845 | +23% | 42.5 → 15.2 GiB |
| Llama-3.1-8B-Instruct | 53,613 | 45,207 | −16% | 14.4 → 13.6 GiB |
| Qwen3-8B | 47,644 | 44,811 | −6% | 15.1 → 14.4 GiB |
| Qwen3-30B-A3B (MoE, Liger's fused experts) | 37,475 | 31,665 | −16% | 37.0 → 36.8 GiB |

Bhaskera's fused linear + CE head already removes the `[tokens × vocab]` logits for Llama and the Qwen models, and there Liger's extra kernels cost throughput. Gemma-2 soft-caps its logits, which that head does not support; Liger's Gemma-2 path fuses the soft-capped loss and saves 27 GiB per GPU. Hence the default `use_liger_kernel: auto` — Liger only where the fused head is unavailable. Where the two runs saw the same batches (Qwen3-8B, Qwen3-30B-A3B) the losses match step by step to BF16 rounding, and the MoE auxiliary loss agrees to four digits.

### Hybrid Mamba / latent MoE (EKA-1)

`soketlabs/EKA-1`: Mamba-2, latent-MoE and MLA layers, remote code; `mamba-ssm` 2.3.2.post1 and `causal-conv1d` 1.7.0 (`setup.sh --ssm`). Data: the first 2,000 UltraChat 200k conversations, one per row (2,048 tokens) for SFT, or joined as plain text into full chunks for CPT (recipe in [`configs/benchmarks/README.md`](../configs/benchmarks/README.md)). Micro-batch 1. SFT: accumulation 4; CPT: none. LoRA r = 16 (lr 2e-4 SFT, 1e-4 CPT); full fine-tuning lr 1e-5. Configs: `train_eka1_*`, `train_cpt_eka1_lora.yaml`.

Packed rows are refused for this model: its Mamba layers carry state across documents, so the isolation probe fails. SFT rows are therefore padded; padding is excluded from tok/s, and the median padding share is shown.

| Setup | GPUs | Context | tok/s (median) | range | tok/s per GPU | Padding | Peak memory / GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| LoRA, DDP | 7 | 2,048 | 19,910 | 10,500 – 22,851 | 2,844 | 40% | 61.6 GiB |
| LoRA, FSDP2 `FULL_SHARD` | 8 | 2,048 | 10,872 | 6,645 – 12,547 | 1,359 | 38% | 13.3 GiB |
| LoRA, FSDP2 `SHARD_GRAD_OP` | 8 | 2,048 | 10,934 | 6,691 – 12,921 | 1,367 | 38% | 56.0 GiB |
| full, FSDP2 `FULL_SHARD` ¹ | 8 | 2,048 | 8,140 | 5,123 – 9,405 | 1,018 | 40% | 34.3 GiB |
| LoRA CPT, FSDP2 | 7 | 8,192 | 50,941 | 31,128 – 51,539 | 7,277 | 0% | 16.8 GiB |
| LoRA CPT, FSDP2 | 7 | 32,768 | 57,441 | 41,466 – 57,630 | 8,206 | 0% | 26.3 GiB |
| LoRA CPT, FSDP2 | 8 | 65,536 | 51,448 | 43,571 – 51,741 | 6,431 | 0% | 39.4 GiB |

<sub>¹ 40 steps with validation and a checkpoint every 20 steps (the run that was also exported and reloaded). The other rows: 15 steps (8k CPT: 30), nothing else on the GPUs used. Some rows ran on 7 GPUs (one GPU of the node was not available); compare per-GPU throughput. Runs from 2026-12-24, before the seeding fix in `CHANGELOG.md`; it changes which random LoRA initialisation is used, not the computation.</sub>

### Multi-node (2 nodes, NCCL over AWS EFA)

Llama-3.1-8B-Instruct, full fine-tuning, LongAlign-10k packed at 32,768 tokens, FSDP2 `FULL_SHARD` over all ranks, micro-batch 1. Ray cluster started by hand (`ray start` on each node, `RAY_ADDRESS` for `bhaskera-train`); NCCL used the aws-ofi-nccl plugin over EFA with RDMA (`efa-direct`, 32 NICs). Config: [`configs/benchmarks/train_multinode_llama31_8b_full_32k.yaml`](../configs/benchmarks/train_multinode_llama31_8b_full_32k.yaml).

| Setup | GPUs | tok/s (median) | range | tok/s per GPU | Peak memory / GPU |
|---|---:|---:|---:|---:|---:|
| 1 node | 8 × H100 | 37,260 | 31,399 – 42,738 | 4,657 | 26.3 GiB |
| 2 nodes | 12 × H100 (8 + 4) | 52,289 | 44,281 – 64,408 | 4,357 | 24.4 GiB |

Per-GPU throughput across two nodes is 94% of single-node. The second node was shared: its other four GPUs ran unrelated jobs during the measurement (CPU, PCIe and network were shared with them), so this is a conservative figure. Peak memory per GPU drops because FSDP2 shards parameters, gradients and optimizer state over 12 ranks instead of 8. A cleaner scaling study (2 × 8, 4 × 8 nodes) is future work.

## Correctness checks

Speed is only useful if the numbers are right. These checks were run on the same node and software stack:

| Check | Result |
|---|---|
| Packed-document isolation: ∂ loss(doc 2) / ∂ embeddings(doc 1) in a packed row | **exactly 0** on all seven models (the run refuses to start otherwise) |
| Grouped-GEMM MoE vs. the model's native expert loop, fp32 | loss and gradients agree to ~1e-6 (Liger's fused CE kernel adds ~5e-4 in fp32 gradients; irrelevant in BF16) |
| Grouped GEMM vs. the model's own expert loop in training (same batches) | loss identical at all 40 steps (Sarvam-30B CPT, 8 GPUs); Param2 full fine-tuning and CPT match to BF16 rounding |
| Activation-checkpoint recompute vs. forward, Sarvam-30B, 19 layers, 8 GPUs | every module's output identical (router, norms, attention, experts) for both the fused and the native expert path |
| Export → `vllm` serving, every validation export (10 setups, 7 architectures) | each loads in vLLM 0.34 and generates coherent text; mean per-token log-prob on a fixed passage is within 0.12 of the base model's (Sarvam-30B: 0.4 full fine-tuning, 0.7 CPT — the trained exports score the passage *better* than the base; the base scores it identically in vLLM and HF transformers) |
| Liger Kernel on vs. off, same input, fp32 (4-layer truncated models, one process per setting) | Gemma-2-9B (soft-capped logits, Liger's fused loss): loss identical, gradient cosine 1.000000, max relative error 2.7e-5; Llama-3.1-8B: loss identical, max relative error 3.2e-6 |
| Checkpoint → resume | resumed runs continue at the next step with weights, optimizer state and data position restored (train 12 steps, resume to 18, per architecture) |
| transformers 5 vs. 4.57 forward pass, fp32 | logits within 2e-6, identical argmax, on all seven models |
| Streamed / exported tensor names and shapes vs. the source checkpoint's safetensors headers | **identical** on all seven models (LoRA merged, fused experts split back, transformers 5 conversions reverted) |
| Train → export → vLLM 0.34: token log-probs of the served model vs. the trainer | mean abs. difference 0.010 (OLMoE full fine-tune, FSDP2) and 0.080 (Param2 LoRA; BF16 routing near-ties) |
| In-place weight sync: push only changed tensors into a running base-model vLLM engine | outputs identical (max abs. difference 0) to vLLM loading the full trained export (Param2) |
| `bhaskera-infer` vLLM vs. HF `generate()` backends | identical prompt token ids on all seven models; greedy outputs match for most dense prompts, MoE outputs diverge only after a shared prefix (BF16 routing near-ties) |


### Train → checkpoint → resume → export, per architecture

Each setup trains 12 steps saving checkpoints at steps 6 and 12, is restarted with `max_steps: 18` and the same `save_dir`, and is then converted with `bhaskera-export --latest` on CPU (LoRA runs: `--lora both`). 8× H100, FSDP2 unless noted.

| Setup | First run | Resumed run | Samples skipped on resume | Export |
|---|---|---|---:|---|
| Llama-3.1-8B, full, packed 2k | steps 1–12 | from step 12 → 13–18 | 48 | merged ✓ |
| Qwen3-8B, full, packed 2k | steps 1–12 | from step 12 → 13–18 | 48 | merged ✓ |
| Gemma-2-9B, full, packed 2k | steps 1–12 | from step 12 → 13–18 | 48 | merged ✓ |
| OLMoE-1B-7B, full, packed 2k | steps 1–12 | from step 12 → 13–18 | 48 | merged ✓ |
| OLMoE-1B-7B, LoRA, DDP | steps 1–12 | from step 12 → 13–18 | 48 | merged + adapter ✓ |
| Qwen1.5-MoE-A2.7B, LoRA | steps 1–12 | from step 12 → 13–18 | 48 | merged + adapter ✓ |
| Param2-17B, LoRA (grouped GEMM) | steps 1–12 | from step 12 → 13–18 | 48 | merged + adapter ✓ |
| Param2-17B, full, native expert loop | steps 1–12 | from step 12 → 13–18 | 48 | merged ✓ |
| Sarvam-30B, full (grouped GEMM, fp32 router units) | steps 1–12 | from step 12 → 13–18 | 48 | merged ✓ |
| Sarvam-30B, CPT, native expert loop | steps 1–12 | from step 12 → 13–18 | 48 | merged ✓ |

Each rank skips the 48 rows it had already consumed (micro-batch 4 × 12 steps), so the resumed run continues on unseen data, with the optimizer state and learning-rate schedule of step 12.

## Methodology

### Hardware and software

| | |
|---|---|
| GPUs | 8× NVIDIA H100 80GB HBM3 (SXM), one node, NVLink |
| Software | torch 2.14.0 + CUDA 13.0, transformers 5.22.2, flash-attn 2.8.3, vLLM 0.34.0, PEFT 0.22.0, Ray 2.60.1, liger-kernel 0.8.5, Python 3.12, driver 580.105 |
| Precision | BF16 parameters and compute (FSDP2 `MixedPrecisionPolicy`), FP32 gradient reduction, FP32 routers where the checkpoint keeps them |
| Common settings | FSDP2 `FULL_SHARD` (unless DDP is noted), activation checkpointing per decoder layer, fused linear + CE head, AdamW (fused), no Liger kernels (except the Liger section), no `torch.compile` |

### What is measured

- **tok/s** — real tokens processed per second by all 8 GPUs together: token counts are summed across ranks every step (an all-reduce, not rank 0 × 8) and divided by the step's wall-clock time. **Padding is not counted**; prompt tokens are (they run forward and backward like any other; only the loss ignores them). Step time covers data loading, forward, backward, gradient reduction and the optimizer step.
- **tok/s per GPU** — tok/s ÷ 8.
- **Padding** — share of tensor positions that held padding (unpacked batches pad every row to the longest; packed bins pad only their tail).
- **Peak memory** — `torch.cuda.max_memory_allocated` on rank 0 (allocator level; `nvidia-smi` shows more because of the caching allocator and the CUDA context).
- **Statistics** — 25–40 optimizer steps per run (64k: 15). The first 5 steps (warm-up, allocator growth) are excluded; tables show the **median** over the remaining steps and the min–max range. The range is wide for packed long-context runs because each step sees different document lengths (attention cost grows with length²).

MFU is deliberately not reported: it depends on a FLOP-counting convention (causal halving, recompute, LoRA, MoE routing) and an assumed hardware peak, while tok/s is measured directly. The model facts below are given so readers can derive FLOP-based figures with their convention of choice.

### Models

| Model | Type | Total params | Active params per token (excl. embedding table) | Experts | Layers | Attention width (heads × head_dim) | Max positions |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | dense | 8.03 B | 7.50 B | — | 32 | 4096 | 131,072 |
| Qwen3-8B | dense | 8.19 B | 7.57 B | — | 36 | 4096 | 40,960 |
| Gemma-2-9B-it | dense (tied embeddings, sliding window 4096 on alternate layers) | 9.24 B | 9.24 B | — | 42 | 4096 | 8,192 |
| OLMoE-1B-7B-0924 | MoE, stacked experts | 6.92 B | 1.18 B | 64, top-8 | 16 | 2048 | 4,096 |
| Qwen1.5-MoE-A2.7B | MoE, stacked experts + shared expert | 14.32 B | 2.38 B | 60, top-4 | 24 | 2048 | 8,192 |
| Param2-17B-A2.4B-Thinking | MoE, remote code, per-expert modules | 17.15 B | 2.55 B | 64, top-6, 2 shared | 21 | 2048 | 32,768 |
| Qwen3-30B-A3B | MoE, stacked experts | 30.53 B | 3.04 B | 128, top-8 | 48 | 4096 | 40,960 |
| Sarvam-30B | MoE, remote code, per-expert modules, fp32 sigmoid router | 32.15 B | 3.45 B | 128, top-6, 1 shared | 19 | 4096 | 131,072 |
| EKA-1 | hybrid: Mamba-2, latent MoE, MLA; remote code | 26.3 B | ~3.6 B | 128, top-6, 2 shared | 52 | — | — |

### Datasets

- **UltraChat 200k** (`HuggingFaceH4/ultrachat_200k`, `train_sft`), chat-template rendered, assistant-only labels, `seq_len` 2048.
- **FineWeb-Edu** (`HuggingFaceFW/fineweb-edu`, `sample-10BT`, first 60,000 documents) for continual pre-training: concatenated into continuous 2,048-token rows (no padding), all tokens trained.
- **LongAlign-10k** (`THUDM/LongAlign-10k`, file `long.jsonl`, 9,888 long-document QA conversations; the dataset's own length field spans 8.2k–65.5k tokens, median 12.6k, p90 35.8k), assistant-only labels, packed. Conversations longer than `seq_len` are truncated.

### Status of these numbers

- **Measured, single run per configuration.** Each row is one logged run of the released code on the stated hardware. Medians and min–max ranges are taken over that run's steps after the first 5 (warm-up and startup excluded); they show step-to-step variation, not run-to-run variation. Repeated runs of the grouped-GEMM Sarvam configurations on different days agreed within 1–2%.
- **Global batch.** Every row uses 8 GPUs (EKA-1: 7 or 8, as stated); one optimizer step processes 8 × micro-batch rows (no gradient accumulation), i.e. 32 rows of 2,048 tokens at 2k and 8 rows at 32k / 64k (the 2-node row: 12).
- **Exact inputs.** Model revisions (Hugging Face commit): Llama-3.1-8B-Instruct `0e9e39f2`, Qwen3-8B `b968826d`, Gemma-2-9B-it `11c9b309`, OLMoE-1B-7B-0924 `6d84c485`, Qwen1.5-MoE-A2.7B `1a758c50`, Param2-17B-A2.4B-Thinking `a4961823`, Sarvam-30B `2784c524`, Qwen3-30B-A3B `ad44e777`, EKA-1 `f343b6eb`. Datasets: UltraChat 200k `8049631c`, FineWeb-Edu `87f09149` (first 60,000 documents of `sample-10BT`), LongAlign-10k `long.jsonl` from the dataset repository.
- **Not independently reproduced.** These are the maintainers' measurements; run the configs below on the same GPU type to check them.

### Reproducing

```bash
bhaskera-tokenize --config configs/benchmarks/<tokenize config>.yaml --split train
bhaskera-train    --config configs/benchmarks/<train config>.yaml --num-workers 8
```

The step log line carries `tok/s`, `pad` and `peak_mem`; the full metric set (`throughput/*`) goes to the configured tracker.

Turn a run's log into the numbers reported here (median after 5 warm-up steps, range, per GPU, padding, peak memory):

```bash
bhaskera-train --config ... --num-workers 8 2>&1 | tee run.log
python scripts/summarize_run.py --gpus 8 run.log
```
