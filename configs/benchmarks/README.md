# Benchmark configs

The exact configs behind [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md). Paths are relative to the repository root: tokenised caches go to `data/cache/`, checkpoints to `checkpoints/`, and LongAlign-10k's `long.jsonl` is expected at `data/raw/LongAlign-10k/long.jsonl` (download it from `THUDM/LongAlign-10k` on the Hugging Face Hub).

| Prefix | What |
|---|---|
| `tok_*` | UltraChat 200k, 2,048 tokens, one conversation per row |
| `tokpack_*` | UltraChat 200k, 2,048 tokens, packed |
| `toklong_*` | LongAlign-10k, packed, 8k–128k tokens |
| `train_<model>_*` | 2,048-token runs on unpacked rows |
| `train_pack_*` | 2,048-token runs on packed rows |
| `train_long_*` | long-context runs; `_noce` = fused linear-CE disabled (shows the out-of-memory), `_native` = model's own MoE expert loop |
| `*_native` | `moe.expert_backend: native` baseline for the MoE speed-up |
| `train_multinode_*` | the 2-node run (start Ray on each node, then `RAY_ADDRESS=<head>:<port> bhaskera-train ...`) |

```bash
bhaskera-tokenize --config configs/benchmarks/toklong_llama31_8b.yaml --split train
bhaskera-train    --config configs/benchmarks/train_long_llama31_8b_full.yaml --num-workers 8
```

The cache directory name (`<dataset>_<hash>`) is a hash of model, sequence length, dataset, format and packing flags, so tokenising with these configs produces exactly the `tokenized_path` the training configs reference.
