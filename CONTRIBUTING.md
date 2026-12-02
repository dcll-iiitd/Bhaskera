# Contributing to Bhaskera

Thanks for helping. Bug reports, model-compatibility reports, docs fixes and features are all welcome.

## Ground rules

1. **No model names in code paths.** Architecture-dependent behaviour comes from structural detection (`src/bhaskera/introspect.py`), numerically verified candidate sets (`models/moe_fused.py`), or generic compatibility tables (`models/remote_compat.py`). If a new model breaks, extend one of those — never add `if "llama" in name`.
2. **Verify fast paths, don't assume them.** A kernel substitution must check its result against the model's own forward (see the MoE plan verification and the packed-document isolation probe) and fall back with a logged reason.
3. **Stay site-neutral.** No absolute paths, hostnames, partitions or cluster tooling in code, configs or docs; detect at runtime and allow an environment-variable override.
4. **Performance claims come from logged runs.** Report real-token tok/s, context length, peak memory and the exact GPU model, with the config used (see `docs/BENCHMARKS.md`).

## Development setup

```bash
bash setup.sh --dev            # GPU machine; or: bash setup.sh --cpu --dev
source .venv/bin/activate
pytest src/bhaskera/tests src/bhaskera/inference/tests -q
ruff check --select F src/
pre-commit install             # optional: run the same checks before every commit
```

The test suite is CPU-only and builds tiny random models, so it runs anywhere in about a minute (including two-process DDP and a local Ray instance). DDP correctness, resume and data sharding are covered by multi-process CPU tests; FSDP2, NCCL and vLLM paths are validated by running a job (see docs/RELEASE_VALIDATION.md) — include the config, GPU type and log excerpt in your pull request.

## Code style

- Python ≥ 3.11, four-space indentation, type annotations, `from __future__ import annotations`.
- `snake_case` modules and functions, `PascalCase` classes, `UPPER_SNAKE_CASE` constants; line length 100 (`ruff`).
- Keep heavy optional imports (vLLM, bitsandbytes, Liger, plugins) lazy so Ray serialisation and minimal installs keep working.
- Comments explain *why* a constraint exists, not what the next line does.
- Extend registries through their decorators (`@register`, `@register_format`, `@register_metric`, `@register_benchmark`, `@register_optimizer`, `@register_model`) — see docs/ARCHITECTURE.md §7.

## Pull requests

- Keep the first commit line short and imperative; explain behaviour, migration and distributed trade-offs in the body.
- Describe what changed, how you validated it (commands, hardware), and any config or checkpoint compatibility impact.
- Update the relevant README / guide and example YAML when public behaviour changes, and add an entry to `CHANGELOG.md`.

By contributing you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
