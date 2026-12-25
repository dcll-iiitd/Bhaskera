# Release validation — 3.0.0

What was run to validate this release, on which software and hardware, and with what result. Public compatibility claims in the README and the [benchmarks](BENCHMARKS.md) are limited to what is listed here.

## Environment

| | |
|---|---|
| GPUs | 8× NVIDIA H100 80GB HBM3 (SXM5) per node, NVLink; 2-node runs over AWS EFA (aws-ofi-nccl, RDMA) |
| Software | torch 2.14.0 + CUDA 13.0, transformers 5.22.2, PEFT 0.22.0, vLLM 0.34.0, Ray 2.60.1, flash-attn 2.8.3, liger-kernel 0.8.5, Python 3.12, NVIDIA driver 580.105 (hybrid-model runs: + mamba-ssm 2.3.2.post1, causal-conv1d 1.7.0) |
| CI | GitHub Actions, CPU only, Python 3.11 and 3.12 (`.github/workflows/tests.yml`) |

## Automated tests (CPU, every commit)

`pytest src/bhaskera/tests src/bhaskera/inference/tests` — about a minute on a laptop CPU.

| Area | What is checked |
|---|---|
| Loss normalisation | gradient accumulation and **two-process DDP (gloo)** with unequal target-token counts equal a single-process reference over the concatenated global batch; fused linear-CE `sum` / `mean` equal plain cross-entropy; a partial last accumulation group is trained |
| Resume | interrupted-then-resumed training equals uninterrupted training **bit for bit** — one process and **two ranks**, mid-epoch and at an epoch boundary, with dropout (per-rank RNG), LR schedule, epoch cursor and data position; a sensitivity test shows the runs diverge without RNG restore; newest-N retention; half-written checkpoints ignored |
| Data | rows with no supervised token after truncation are dropped (truncation before / inside / at the end of the answer); Ray Data worker shards are disjoint with equal batch counts for even and uneven sizes; tokenisation cache: content identity, atomic publication, interrupted and concurrent builds |
| MoE | load-balancing loss distinguishes balanced from collapsed routing and has a gradient for every routing format, checked by finite differences; expert ids captured from tuple routers; router z-loss; grouped-GEMM experts equal the model's own forward |
| Config | every shipped example and benchmark config validates; unsupported settings (FP16, QLoRA + FSDP, unknown sharding strategies, …) are rejected before launch; every YAML key reaches the config; reduce-dtype resolution |
| FSDP2 variants | `FULL_SHARD`, `SHARD_GRAD_OP`, `HYBRID_SHARD` (2 × 2 mesh), `HYBRID_SHARD_ZERO2`, CPU offload (1-D and 2-D), activation checkpointing off, bf16 parameters / bf16 reduction and native MoE experts, each through the real training loop on **four gloo processes**, equal to a DDP reference (fp32: 1e-5); interrupted-then-resumed equals uninterrupted **bit for bit** under five variants; checkpoints resume across variants (1-D ↔ 2-D mesh, GPU ↔ host memory); export streams the full weights under each; per-expert units with native experts refused |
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

## GPU validation — unreleased changes (2026-12-24)

Hybrid state-space / latent-MoE model: [soketlabs/EKA-1](https://huggingface.co/soketlabs/EKA-1) (26.3B total / ~3.6B active; 52 layers of Mamba-2, latent-MoE and MLA attention; 128 routed experts top-6 + 2 shared; remote code). One node, 8× H100, FSDP2, bf16, seq_len 2048, batch 1 × grad_accum 4 per GPU, 40 steps, LoRA r=16 (lr 2e-4) unless noted; `mamba-ssm` 2.3.2.post1 + `causal-conv1d` 1.7.0. No code path names the model.

| Check | Result |
|---|---|
| Load | the released code's inference-only router (`assert not self.training`) is adapted for training (24 routers); 24 / 24 latent-MoE blocks run grouped-GEMM experts, verified per block (probe error 1.9e-3); 21 non-persistent RoPE buffers rebuilt from the model's own constructor; base-model held-out losses on four conversations 4.4547 / 3.7094 / 2.7735 / 2.7150 |
| Native expert loop | refused at load on every rank: the released expert loop runs under `torch.no_grad()`, so routed experts could not train (`moe.expert_backend: native` → error naming the block and the fix) |
| Packed rows | refused at the first step by the isolation probe (Mamba layers carry state across documents) |
| LoRA train → validate → checkpoint → HF export → reload | 11.0k tok/s (median after 5 warm-up steps), peak 16.5 GiB / GPU; val loss 0.9830 (step 20) → 0.9757 (step 40); export 9,910 tensors / 49 GiB reloads with no missing or non-finite weight; held-out losses 4.0277 / 3.1958 / 2.6120 / 2.6507 |
| Full fine-tuning (lr 1e-5) → export → reload | 8.1k tok/s, peak 34.3 GiB / GPU; val loss 1.0407 → 1.0360; export reloads cleanly; held-out losses 4.4234 / 3.6758 / 2.7605 / 2.7061 |
| Parameters without gradient | reported after step 1. LoRA: 112 of 356 tensors (34.7 % of LoRA parameters) — the model's own code reads `linear_fc1.{gate,up}_proj.weight` directly (bypassing LoRA there) and the multi-token-prediction head is not run in training; full fine-tuning: the 23 MTP-head tensors (3.9 %) |
| Resume from a periodic checkpoint (step 20 → 40) | steps 21–40 match the uninterrupted run within 0.0015 loss; val loss at 40: 0.97607 vs 0.97598 |
| Graceful stop (`STOP` file at step 8) → resume | all ranks stop after step 9, checkpoint `step_0000009`, `STOP` renamed, `STOPPED` marker, exit code 75; rerun resumes at 9 and matches the uninterrupted run within 0.0017 loss; val loss at 40: 0.97622; export written |
| Post-evaluation data order | with the fix, runs continue identically after the step-20 evaluation (above); before it, two identical runs differed by up to 0.13 loss in the step after it (unseeded rebuild) |

These runs used `FULL_SHARD` and predate the seeding fix below: their LoRA matrices were a patchwork of the ranks' random inits (valid, but not rank 0's). Re-measured after the fix in the same setup (20 steps, batch 1 × grad_accum 2): 10.8k tok/s, 13.3 GiB. Throughput rows come from runs with no other job on the node; the resume and stop rows ran before the RoPE-buffer fix (they compare runs with each other; on the held-out texts the fix moved base losses by ≤ 0.007).

Not validated for this model: serving (vLLM needs the model author's patch; HF `generate` in the released code does not run under transformers 5.22), training the multi-token-prediction head.

## GPU validation — FSDP2 variants (2026-12-24 / 25)

Every FSDP2 variant Bhaskera offers, on one node with 8× H100, full fine-tuning, bf16 parameters, seq_len 2048, batch 1 × grad_accum 2, 20 steps on the same tokenized SFT set, checkpoint every 10 steps. Each variant is compared with `FULL_SHARD` step by step; "loss Δ" is the largest per-step difference on steps whose padding share matches (Ray's streaming split occasionally hands one step different rows — 0–2 of 20 steps per run, visible as a different padding share). `HYBRID_*` use a 2 × 4 mesh (`hybrid_shard_size: 4`). tok/s is the mean over steps 3–20 (real tokens, all ranks).

| Variant | Qwen3-8B (dense) | OLMoE-1B-7B (MoE, grouped GEMM) | Param2-17B-A2.4B (MoE, remote code) | EKA-1 LoRA (hybrid Mamba / latent MoE, remote code) |
|---|---|---|---|---|
| `FULL_SHARD` (reference) | 14.7k tok/s · 14.6 GiB | 31.6k · 11.4 GiB | 17.0k · 25.4 GiB | 10.8k · 13.3 GiB |
| `SHARD_GRAD_OP` | 15.1k · 25.7 GiB · Δ 0.0017 | 34.4k · 21.6 GiB · Δ 0.0014 | 18.8k · 52.1 GiB · Δ 0.0020 | 11.9k · 56.0 GiB · Δ 0.0025 |
| `HYBRID_SHARD` 2×4 | 14.3k · 29.3 GiB · Δ 0.0013 | 20.6k · 23.2 GiB · Δ 0.0020 | 15.5k · 55.3 GiB · Δ 0.0022 | 11.7k · 19.4 GiB · Δ 0.0022 |
| `HYBRID_SHARD_ZERO2` 2×4 | 15.3k · 33.5 GiB · Δ 0.0019 | 31.7k · 28.4 GiB · Δ 0.0033 | 8.2k · 68.9 GiB · Δ 0.0016 | 11.9k · 62.2 GiB · Δ 0.0018 |
| `cpu_offload` | 3.1k · 7.0 GiB · Δ 0.0014 | 4.1k · 5.0 GiB · Δ 0.0023 | 1.9k · 9.4 GiB · Δ 0.0019 | 5.9k · 7.1 GiB · Δ 0.0017 |
| `HYBRID_SHARD` 2×4 + `cpu_offload` | 1.8k · 14.1 GiB · Δ 0.0019 | 2.2k · 10.4 GiB · Δ 0.0019 | 1.0k · 23.3 GiB · Δ 0.0020 | 3.8k · 7.1 GiB · Δ 0.0015 (steps 1–19) ² |
| activation checkpointing off | 18.8k · 27.8 GiB · Δ 0.0016 | 36.5k · 16.9 GiB · Δ 0.0014 | 18.9k · 34.3 GiB · Δ 0.0032 | 14.8k · 24.6 GiB · Δ 0.0016 |
| `reduce_dtype: bfloat16` | 15.4k · 13.5 GiB · Δ 0.045 | 34.3k · 10.7 GiB · Δ 0.0016 | 18.7k · 23.8 GiB · Δ 0.0019 | 11.3k · 13.3 GiB · Δ 0.0021 |
| Resume at step 10, same variant | Δ 0.0009 | Δ 0.0013 (steps 11–20) | Δ 0.0013 | Δ 0.0020 |
| Resume at step 10 under `HYBRID_SHARD` 2×4 + `cpu_offload` (checkpoint written by `FULL_SHARD`) | Δ 0.0012 | Δ 0.0008 | Δ 0.0016 | Δ 0.0020 |

² step 20 alone differs by 0.0078 (one step handed different rows; the 1-D offload run shows the same once, 0.0048 at step 18). EKA-1 runs use LoRA (r 16, lr 2e-4) on the full 26B model; the other columns are full fine-tuning (lr 1e-5).

**A bug this matrix found.** The first EKA-1 HSDP runs sat a steady 0.01 above `FULL_SHARD` (steps 4–7) with a different step-1 gradient norm (0.28 vs 0.39). Cause: workers were seeded per rank *before* the model was built, so each rank initialised its LoRA matrices differently, and FSDP2 shards each rank's own copy — under HSDP the two replicas of a shard trained different weights. Ruled out on the way, one variable at a time: data, dropout, fused CE, aux loss, gradient accumulation, activation checkpointing. Fixed (identical build seed; `replicate_trainable_from_rank0` before sharding — on a per-rank-seeded build it found and replaced 178 differing LoRA tensors); the EKA-1 column above is after the fix, with step-1 gradient norms now identical across all variants (0.3516). Models whose weights all load from the checkpoint (the other columns) were not affected.

**Native expert loop under every variant** (OLMoE with `moe.expert_backend: native`, `set_reduce_scatter_unused_params`): all eight variants train (Δ ≤ 0.0021 vs its `FULL_SHARD`), resume Δ 0.0019 (same variant) / 0.0013 (under `HYBRID_SHARD` + `cpu_offload`); 1.3–4.8k tok/s — the per-expert loop is 7–24× slower than grouped GEMM, which is why `auto` fuses whenever the probe verifies.

What the numbers say:
- **Every variant trains the same model**: per-step losses agree within 0.0033 of `FULL_SHARD` (one-step outliers aside, ²) — the size of bf16 all-gather / reduction-order noise; bf16 gradient reduction on the dense model drifts further (0.045 by step 20), which is why fp32 reduction is the default. DCP checkpoints reshard between variants: a `FULL_SHARD` checkpoint resumes on a 2-D mesh with host-memory state and continues the same run.
- **CPU offload is a memory option, not a speed option**: it cuts peak per-GPU memory by 52–63 % and costs 5–9× in throughput here (the optimizer step runs on the CPU).
- **HSDP on one node only adds communication** — gradients are reduce-scattered within the shard group and then all-reduced across replicas over the same NVLink. It is meant for multi-node jobs, where all-gathers stay inside a node; **multi-node HSDP is not validated in this release** (one node was available).
- `SHARD_GRAD_OP` trades up to ~2× peak memory for 2–11 % throughput, activation checkpointing off ~1.2–1.9× memory for 12–28 %; `HYBRID_SHARD_ZERO2` on Param2 ran at 69 GiB of 80, where allocator pressure costs throughput.
- Param2's own (released) expert loop runs under `torch.no_grad()`: `moe.expert_backend: native` is refused at load on every rank, as designed; grouped-GEMM experts train it.

## Supported vs. not validated

- **Validated:** FSDP2 `FULL_SHARD`, `SHARD_GRAD_OP`, `HYBRID_SHARD` / `HYBRID_SHARD_ZERO2` (one node, 2 × 4 mesh), CPU offload (1-D and 2-D meshes), resume across variants, DDP, BF16 compute with FP32 gradient reduction, single node and a 2-node Ray cluster, the eight models in the README.
- **Implemented, not validated in this release:** multi-node HSDP, SLURM launch via `scripts/submit.sh`, W&B, HellaSwag / ARC-Challenge benchmarks.
- **Rejected at config load:** FP16 training, QLoRA with FSDP. Rejected at wrap: per-expert FSDP units with native experts.

## Re-running the GPU checks

```bash
# per architecture: train -> resume -> export (configs in configs/benchmarks/, with checkpoint.enabled and
# save_interval 6 steps; run once with max_steps 12, then again with 18 and the same save_dir)
bhaskera-train  --config <config> --num-workers 8
bhaskera-export --config <config> --latest --out export/<name> [--lora both]
vllm serve export/<name>
```
