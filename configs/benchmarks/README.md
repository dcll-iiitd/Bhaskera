# Benchmark configs

The exact configs behind [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md). Paths are relative to the repository root: tokenised caches go to `data/cache/`, checkpoints to `checkpoints/`, and LongAlign-10k's `long.jsonl` is expected at `data/raw/LongAlign-10k/long.jsonl` (download it from `THUDM/LongAlign-10k` on the Hugging Face Hub).

| Prefix | What |
|---|---|
| `tok_*` | UltraChat 200k, 2,048 tokens, one conversation per row |
| `tokpack_*` | UltraChat 200k, 2,048 tokens, packed |
| `toklong_*` | LongAlign-10k, packed, 8k–128k tokens |
| `tokcpt_*` | FineWeb-Edu (first 60,000 documents of `sample-10BT`), continuous 2,048-token rows for CPT |
| `train_<model>_*` | 2,048-token runs on unpacked rows |
| `train_pack_*` | 2,048-token runs on packed rows (`*_full` = full fine-tuning) |
| `train_cpt_*` | continual pre-training on FineWeb-Edu, full parameters |
| `train_long_*` | long-context runs; `_noce` = fused linear-CE disabled (shows the out-of-memory), `_native` = model's own MoE expert loop |
| `*_native` | `moe.expert_backend: native` baseline for the MoE speed-up |
| `*_liger` | `model.use_liger_kernel: true` counterpart of the same run (the Liger comparison) |
| `train_long_param2_* / train_long_sarvam30b_*` | grouped GEMM vs. native at 32k (Param2, Sarvam) and 64k (Sarvam, LoRA) |
| `train_multinode_*` | the 2-node run (start Ray on each node, then `RAY_ADDRESS=<head>:<port> bhaskera-train ...`) |

```bash
bhaskera-tokenize --config configs/benchmarks/toklong_llama31_8b.yaml --split train
bhaskera-train    --config configs/benchmarks/train_long_llama31_8b_full.yaml --num-workers 8
```

The cache directory name (`<dataset>_<hash>`) is a hash of model, sequence length, dataset, format and packing flags, so tokenising with these configs produces exactly the `tokenized_path` the training configs reference.

The CPT configs read FineWeb-Edu from `data/raw/fineweb-edu-60k/`. Recreate that slice with:

```python
import os
from datasets import Dataset, load_dataset

os.makedirs("data/raw/fineweb-edu-60k", exist_ok=True)
ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
rows = [{"text": r["text"]} for r in ds.take(60_000)]
Dataset.from_list(rows).to_parquet("data/raw/fineweb-edu-60k/part0.parquet")
```

