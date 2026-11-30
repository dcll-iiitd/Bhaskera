# bhaskera.inference

One generation API over two backends.

| Backend | When | What you get |
|---|---|---|
| `vllm` (preferred) | vLLM importable and a GPU present | paged KV cache, continuous batching, CUDA graphs, prefix caching, tensor parallelism; anything else vLLM offers (speculative decoding, fp8 KV, quantization) through `inference.vllm.engine_kwargs` |
| `hf` (fallback) | CPU / MPS, no vLLM, or an architecture vLLM does not implement | plain `transformers` `generate()` with the library's own cache, left-padded micro-batches |

`inference.backend: auto` (default) tries vLLM and falls back to HF with the reason logged; `vllm` or `hf` forces one.

## Usage

```python
from bhaskera.config import load_config
from bhaskera.inference import InferenceEngine

engine = InferenceEngine(load_config("configs/examples/inference.yaml"))
for g in engine.generate(["Explain attention.", [{"role": "user", "content": "Hi"}]]):
    print(g.text, g.reasoning, g.completion_tokens, g.finish_reason)
```

```bash
bhaskera-infer --config configs/examples/inference.yaml --prompt "Explain attention."
bhaskera-infer --model ./export/my-model --prompt-file prompts.jsonl --tp 2 --output-file out.jsonl
bhaskera-infer --model Qwen/Qwen3-8B --backend hf --greedy --prompt "..."
```

A prompt is a string (wrapped as a user turn, plus `inference.system_prompt`, when the tokenizer has a chat template — `chat_template: false` sends it raw) or a list of `{"role", "content"}` messages. `--prompt-file` takes one prompt per line or JSONL rows with `messages` / `prompt`.

## Behaviour shared by both backends

- **Same prompt tokens.** The prompt is rendered once with the tokenizer's chat template and passed as token ids (no BOS added twice), so switching backend never changes what the model sees. Validated: identical prompt token counts on all seven test models; greedy outputs identical for most dense-model prompts, MoE outputs diverge only after a shared prefix (bf16 kernel / routing near-ties).
- **Reasoning split.** If the tokenizer defines a think-style tag pair (`<think>`/`</think>` or similar), the completion is split into `reasoning` and `text` at the closing tag. Templates that put the opening tag in the prompt are handled; a completion cut off inside the block is all reasoning. Detection reads the tokenizer's vocabulary — no model names.
- **Generation** carries `text`, `reasoning`, `raw`, `prompt_tokens`, `completion_tokens`, `finish_reason`.

## Config (`inference:`)

```yaml
inference:
  backend: auto            # auto | vllm | hf
  max_new_tokens: 512
  temperature: 1.0
  top_p: 0.9
  top_k: 50                # <= 0 disables
  do_sample: true          # false → greedy
  repetition_penalty: 1.0
  stop: []
  seed: null
  chat_template: true
  system_prompt: null
  batch_size: 8            # HF fallback micro-batch
  device: auto             # HF fallback: auto (all GPUs) | cuda:N | cpu | mps
  vllm:
    tensor_parallel_size: 1
    gpu_memory_utilization: 0.9
    max_model_len: null
    enable_prefix_caching: true
    kv_cache_dtype: auto   # fp8 on H100 halves KV memory
    enforce_eager: false
    engine_kwargs: {}      # passed to vllm.LLM verbatim
```

Remote-code (`trust_remote_code`) models written for transformers 4 load on the HF fallback through `bhaskera.models.remote_compat` (removed helpers restored, legacy class declarations mapped, non-persistent buffers recomputed) — the same path training uses.

## Removed

The custom TurboQuant / static KV caches, the vLLM TurboQuant monkey-patch, the hand-written speculative decoder and the model-name-specific Param2 helpers were removed: vLLM provides paged/fp8 KV caches and speculative decoding natively, and the reasoning split is now generic.
