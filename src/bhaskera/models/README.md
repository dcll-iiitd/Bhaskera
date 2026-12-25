# `bhaskera.models`

Builds the training model: HF load → introspection → kernel substitution → LoRA / QLoRA. Every step is structural or numerically verified — no code path checks a model or class name.

```
models/
├── loader.py          # build_model(cfg, device) -> (model, ModelProfile); @register_model
├── remote_compat.py   # transformers-4 remote code on transformers 5 (generic tables)
├── moe_fused.py       # grouped-GEMM experts for per-expert ModuleList MoE blocks (verified per block)
├── fused_ce.py        # fused linear + cross-entropy head (no [B, T, vocab] logits)
├── lora.py            # PEFT LoRA, MoE-aware targets, router freezing, strategy-gated dtype
└── quantization.py    # BitsAndBytes NF4 config for QLoRA (DDP only)
```

## `build_model` pipeline

| # | Step | Notes |
|---|---|---|
| 1 | `AutoConfig` | `attn_implementation` is set on the config too — legacy remote code reads `config._attn_implementation`, and setting only the kwarg silently downgrades FA2 to SDPA. `moe.expert_backend: native` selects transformers' eager experts. With `trust_remote_code`, `remote_compat.restore_removed_helpers()` runs first and `honour_legacy_flags()` after. |
| 2 | `AutoModelForCausalLM.from_pretrained` | `dtype=` from `model.dtype`; `low_cpu_mem_usage`; QLoRA quantization config when `model.quantization: qlora`. Remote code: `restore_nonpersistent_buffers()` recomputes buffers transformers 5 leaves uninitialised (e.g. RoPE `inv_freq`). Then **loading checks**: missing / unexpected keys are reported and a missing tensor that is non-finite stops the run (`_check_loading_info`; classes overriding `from_pretrained` get `_check_finite_weights`). Inference-only routers (`assert not self.training`) are adapted for training when safe (`allow_training_of_eval_only_routers`). A warning is logged if the attention implementation in use differs from the one requested. Under FSDP CPU offload the model stays in host memory. |
| 3 | `introspect_model` | `ModelProfile`: decoder-layer class, experts (per-expert `ModuleList` or stacked 3-D containers), routers (weight rows == `num_experts`), LoRA targets, `num_experts` / `experts_per_token`. |
| 4 | Router buffer precision | fp32 router buffers (e.g. expert-correction bias) restored to fp32 after a bf16 load. |
| 5 | Liger Kernel | `model.use_liger_kernel: auto` (default) applies it only when a GPU is present and the fused linear-CE head cannot be used (`fused_ce_blocker`, e.g. soft-capped logits); `true` / `false` force it. `_apply_liger_kernel_to_instance` dispatches on `config.model_type`; failures are warnings. |
| 6 | `apply_fused_moe` | MoE only, see below. Blocks left native must pass `verify_expert_gradients` (one probe per block class): remote code that runs its expert loop under `torch.no_grad()` would otherwise train only the shared experts — the run stops with the block's name and the fix. |
| 7 | `maybe_enable_fused_ce` | `model.fused_linear_ce` (default on); skipped automatically when the model applies final-logit soft-capping. |
| 8 | `apply_lora` | When `lora.enabled`. |

FSDP2 / DDP wrapping happens afterwards in `bhaskera.distributed.wrap_model`.

## `moe_fused.py` — grouped-GEMM experts

For every MoE block whose experts are a per-expert `nn.ModuleList` (common in remote code), Bhaskera infers a *plan* and verifies it before swapping the forward:

1. **Expert MLP** — `nn.Linear` children reading / writing `hidden`; gated vs plain, which projection is the gate, and the activation are chosen by matching `expert(x)` on a probe.
2. **Routing rule** — router returning `[T, E]` logits: softmax / sigmoid, top-k, renormalisation and scaling factors (on the block, router, or config, e.g. `routed_scaling_factor`) are searched. Router returning a tuple (DeepSeek-style gates that already did top-k, expert bias, grouped routing): index / weight tensors are picked by dtype and shape, with the same scale candidates.
3. **Shared experts, latent projections and output structure** — detected and kept: latent MoE (hidden → latent projection, optional norms, latent → hidden) and expert Linears nested one level down are candidates, never assumptions.
4. **Verification** — the fused block must reproduce the block's own output on a random probe at several input scales (`_PROBE_SCALES`), and the routed part alone (output − shared experts) where it is separable; otherwise the block keeps its native forward and the reason is logged (`Fused MoE plan … / kept native — <reason>`). A total-only check once accepted a wrong latent-norm placement (2.8 % error) because the shared expert dominated the output.

Execution: tokens sorted by expert once, one `torch._grouped_mm` per projection (sm90+, bf16, torch ≥ 2.8; sorted per-expert matmuls elsewhere), un-permute — no host syncs. Fused blocks store experts as stacked `experts.w_in` / `experts.w_out`; `bhaskera.serving` maps them back to the original per-expert names. Routers whose checkpoint weights are fp32 are run in fp32 (`router._bhaskera_fp32_unit`, see `distributed/fsdp.py`).

Stacked-expert models (transformers 5: Qwen-MoE, OLMoE, DeepSeek, …) already run transformers' own `grouped_mm` experts and are left alone.

`moe.expert_backend`: `auto` (default) | `grouped_mm` | `loop` | `native`.

## `fused_ce.py` — fused linear + cross-entropy

The output embedding (found with `get_output_embeddings()`) gets a subclass whose forward, only while the training loop arms it with labels, returns the mean CE computed chunk-wise (Liger's fused kernel if installed, else chunked + checkpointed PyTorch). The `[B, T, vocab]` logits are never materialised — at 32k tokens this is 15–19 GB of fp32 logits per GPU. Validation and generation see a plain `nn.Linear`.

## `lora.py` — LoRA

- `target_modules: ["auto"]` → `profile.lora_targets`. With stacked-expert containers (transformers 5) and `include_experts: false`, targets become exact module paths of the non-expert `nn.Linear`s, so PEFT never converts expert parameters into `target_parameters`.
- `include_experts: true` adds expert projections.
- Routers are frozen (`lora.freeze_router`, default on) — only modules introspection identified as routers.
- **dtype:** under FSDP2 the adapters are cast to the base dtype (uniform-dtype shard groups); under DDP they stay fp32 with autocast (bf16 AdamW moments would underflow typical LoRA updates).

## `remote_compat.py` — legacy remote code on transformers 5

Keyed off what the installed library lacks and what the class declares, never the model:

| Mechanism | Fixes |
|---|---|
| `_REMOVED_HELPERS` | helpers removed in v5 that remote code imports (e.g. `is_torch_fx_available`) |
| `_REMOVED_REGISTRY_ENTRIES` | removed registry keys (e.g. `ROPE_INIT_FUNCTIONS["default"]`) |
| `honour_legacy_flags` | `_supports_flash_attn_2` → `_supports_flash_attn`; list-form `_tied_weights_keys` → v5 mapping |
| `restore_nonpersistent_buffers` | non-persistent buffers v5 no longer initialises: copied from a skeleton of the model built from its own config (meta parameters, real buffers), falling back to transformers' `_init_weights` — which alone misses remote RoPE classes and leaves uninitialised memory |
| `allow_training_of_eval_only_routers` | routers that assert eval mode run in eval mode during training, only when train mode fails, eval mode works and the router holds nothing mode-dependent |

Validated against transformers 4.57: fp32 logits within 2e-6 and identical argmax on all seven reference models.

## `quantization.py` — QLoRA

NF4 4-bit base (BitsAndBytes) + full-precision adapters. DDP only — `strategy: fsdp` with `quantization: qlora` fails fast.

## Custom loaders

```python
from bhaskera.models import register_model

@register_model("my-model")
def load(cfg, device):
    return MyCausalLM(...)
```
