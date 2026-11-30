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
| Sarvam-30B (MoE) | LoRA r=16 | 32,768 | 56,628 | 47,918 – 64,537 | 7,078 | 30.0 GiB |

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

### MoE fast path: native experts vs. Bhaskera

Same model, data, and settings; only `moe.expert_backend` differs (`native` runs the model's own per-expert loop).

| Model | Setup | Context length | Native experts (tok/s) | Bhaskera grouped GEMM (tok/s) | Speed-up | Peak memory native → Bhaskera |
|---|---|---:|---:|---:|---:|---:|
| Param2-17B-A2.4B | LoRA r=16 | 2,048 (unpacked) | 13,361 | 53,842 | **4.0×** | 10.5 → 10.2 GiB |
| Sarvam-30B | LoRA r=16 | 32,768 (packed) | 12,592 | 56,628 | **4.5×** | 36.7 → 30.0 GiB |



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
| transformers 5 vs. 4.57 forward pass, fp32 | logits within 2e-6, identical argmax, on all seven models |
| Streamed / exported tensor names and shapes vs. the source checkpoint's safetensors headers | **identical** on all seven models (LoRA merged, fused experts split back, transformers 5 conversions reverted) |
| Train → export → vLLM 0.34: token log-probs of the served model vs. the trainer | mean abs. difference 0.010 (OLMoE full fine-tune, FSDP2) and 0.080 (Param2 LoRA; BF16 routing near-ties) |
| In-place weight sync: push only changed tensors into a running base-model vLLM engine | outputs identical (max abs. difference 0) to vLLM loading the full trained export (Param2) |
| `bhaskera-infer` vLLM vs. HF `generate()` backends | identical prompt token ids on all seven models; greedy outputs match for most dense prompts, MoE outputs diverge only after a shared prefix (BF16 routing near-ties) |


## Methodology

### Hardware and software

| | |
|---|---|
| GPUs | 8× NVIDIA H100 80GB HBM3 (SXM), one node, NVLink |
| Software | torch 2.14.0 + CUDA 13.0, transformers 5.22.2, flash-attn 2.8.3, vLLM 0.34.0, PEFT 0.22.0, Ray 2.60.1, Python 3.12, driver 580.105 |
| Precision | BF16 parameters and compute (FSDP2 `MixedPrecisionPolicy`), FP32 gradient reduction, FP32 routers where the checkpoint keeps them |
| Common settings | FSDP2 `FULL_SHARD` (unless DDP is noted), activation checkpointing per decoder layer, fused linear + CE head, AdamW (fused), no Liger kernels, no `torch.compile` |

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
| Sarvam-30B | MoE, remote code, per-expert modules, fp32 sigmoid router | 32.15 B | 3.45 B | 128, top-6, 1 shared | 19 | 4096 | 131,072 |

### Datasets

- **UltraChat 200k** (`HuggingFaceH4/ultrachat_200k`, `train_sft`), chat-template rendered, assistant-only labels, `seq_len` 2048.
- **LongAlign-10k** (`THUDM/LongAlign-10k`, file `long.jsonl`, 9,888 long-document QA conversations; the dataset's own length field spans 8.2k–65.5k tokens, median 12.6k, p90 35.8k), assistant-only labels, packed. Conversations longer than `seq_len` are truncated.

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
