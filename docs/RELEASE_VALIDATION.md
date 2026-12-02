# Release validation — 3.0.0

What was run to validate this release, on which software and hardware, and with what result. Public compatibility claims in the README and the [benchmarks](BENCHMARKS.md) are limited to what is listed here.

## Environment

| | |
|---|---|
| GPUs | 8× NVIDIA H100 80GB HBM3 (SXM5) per node, NVLink; 2-node runs over AWS EFA (aws-ofi-nccl, RDMA) |
| Software | torch 2.14.0 + CUDA 13.0, transformers 5.22.2, PEFT 0.22.0, vLLM 0.34.0, Ray 2.60.1, flash-attn 2.8.3, liger-kernel 0.8.5, Python 3.12, NVIDIA driver 580.105 |
| CI | GitHub Actions, CPU only, Python 3.11 and 3.12 (`.github/workflows/tests.yml`) |

## Automated tests (CPU, every commit)

`pytest src/bhaskera/tests src/bhaskera/inference/tests` — about a minute on a laptop CPU.

| Area | What is checked |
|---|---|
| Loss normalisation | gradient accumulation and **two-process DDP (gloo)** with unequal target-token counts equal a single-process reference over the concatenated global batch; fused linear-CE `sum` / `mean` equal plain cross-entropy; a partial last accumulation group is trained |
| Resume | interrupted-then-resumed training equals uninterrupted training **bit for bit** — one process and **two ranks**, mid-epoch and at an epoch boundary, with dropout (per-rank RNG), LR schedule, epoch cursor and data position; a sensitivity test shows the runs diverge without RNG restore; newest-N retention; half-written checkpoints ignored |
| Data | rows with no supervised token after truncation are dropped (truncation before / inside / at the end of the answer); Ray Data worker shards are disjoint with equal batch counts for even and uneven sizes; tokenisation cache: content identity, atomic publication, interrupted and concurrent builds |
| MoE | load-balancing loss distinguishes balanced from collapsed routing and has a gradient for every routing format, checked by finite differences; expert ids captured from tuple routers; router z-loss; grouped-GEMM experts equal the model's own forward |
| Config | every shipped example and benchmark config validates; unsupported settings (FP16, HYBRID_SHARD, CPU offload, QLoRA + FSDP, …) are rejected before launch; every YAML key reaches the config; reduce-dtype resolution |
| Other | export (merged / adapter), serving weight stream names, packing isolation probe, transformers-5 compatibility, optimizers, MLflow, Ray isolation, throughput accounting |

## GPU validation (release candidate, 2026-12-01 / 02)

Run by the maintainers on the environment above; logs are kept with the maintainers and summarised here.

| Check | Setups | Result |
|---|---|---|
| Train 12 steps → checkpoint → resume to 18 → HF export | Llama-3.1-8B, Qwen3-8B, Gemma-2-9B, OLMoE (full; LoRA + DDP), Qwen1.5-MoE LoRA, Param2 (LoRA; full with its native expert loop), Sarvam-30B (full; CPT with its native expert loop) — 10 setups, FSDP2 unless noted | all pass: resumed at step 12, 48 consumed rows skipped per rank, exports written (LoRA: merged + adapter) |
| Export → vLLM 0.34 | all 10 exports above | all load and generate; mean per-token log-prob on a fixed passage within 0.12 of the base model (Sarvam: 0.4 / 0.7, scoring better than its base) |
| Native expert loop under FSDP2 + activation checkpointing | Sarvam-30B (128 experts, 19 layers), Param2-17B | recompute identical to forward on all 8 ranks; 40-step runs complete; loss matches the grouped-GEMM run step by step where batches coincide |
| Throughput and memory | every row of [BENCHMARKS.md](BENCHMARKS.md) | measured as documented there |
| After the loss-normalisation and resume changes | Llama-3.1-8B, OLMoE (full; DDP LoRA), Param2 LoRA, Sarvam-30B full, Gemma-2-9B with `use_liger_kernel: auto`; OLMoE train → resume → export | all complete; throughput within 1.5% of the published numbers (e.g. Llama 53,537 vs 53,613 tok/s); per-rank RNG files written and restored |
| Liger Kernel on vs. off, fp32 | Gemma-2-9B, Llama-3.1-8B | identical loss; gradient relative error ≤ 2.7e-5 |
| Multi-node | Llama-3.1-8B full, 32k, 2 nodes (8 + 4 GPUs), NCCL over EFA | completes; 94% of single-node per-GPU throughput |

## Supported vs. not validated

- **Validated:** FSDP2 `FULL_SHARD`, DDP, BF16 compute with FP32 gradient reduction, single node and a 2-node Ray cluster, the eight models in the README.
- **Implemented, not re-validated in this release:** FSDP2 `SHARD_GRAD_OP`, SLURM launch via `scripts/submit.sh`, W&B, HellaSwag / ARC-Challenge benchmarks.
- **Rejected at config load:** FP16 training, HYBRID_SHARD, FSDP CPU offload, QLoRA with FSDP.

## Re-running the GPU checks

```bash
# per architecture: train -> resume -> export (configs in configs/benchmarks/, with checkpoint.enabled and
# save_interval 6 steps; run once with max_steps 12, then again with 18 and the same save_dir)
bhaskera-train  --config <config> --num-workers 8
bhaskera-export --config <config> --latest --out export/<name> [--lora both]
vllm serve export/<name>
```
