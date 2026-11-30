"""
bhaskera-infer — generate with vLLM (preferred) or plain HF generate (fallback).

    bhaskera-infer --config configs/examples/inference.yaml --prompt "Explain attention."
    bhaskera-infer --model ./export/my-model --prompt-file prompts.txt --tp 2
    bhaskera-infer --config configs/examples/inference.yaml --backend hf --prompt "..."

Works on any HF model id or local directory, including ``bhaskera-export``
output. Throughput reported is completion tokens / wall time of the
generate call (all prompts are submitted together).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("bhaskera.infer")
SEP = "─" * 72


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bhaskera-infer", description="Bhaskera inference CLI",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--config", default=None, help="YAML config (model: + inference:)")
    p.add_argument("--model", default=None, help="HF model id or local dir (overrides config)")
    p.add_argument("--backend", default=None, choices=["auto", "vllm", "hf"])
    p.add_argument("--device", default=None, help="HF backend device: auto | cuda:N | cpu | mps")
    p.add_argument("--tp", type=int, default=None, help="vLLM tensor_parallel_size")
    p.add_argument("--trust-remote-code", action="store_true")

    inp = p.add_mutually_exclusive_group(required=True)
    inp.add_argument("--prompt", default=None)
    inp.add_argument("--prompt-file", default=None, metavar="FILE",
                     help="one prompt per line, or a .jsonl of {\"messages\": [...]} / {\"prompt\": ...}")

    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--greedy", "--no-sample", dest="greedy", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--system-prompt", default=None)
    p.add_argument("--no-chat-template", action="store_true",
                   help="send prompts as raw text instead of a chat turn")
    p.add_argument("--show-reasoning", "--show-thinking", dest="show_reasoning",
                   action="store_true", help="print the think block when the model emits one")
    p.add_argument("--output-file", default=None, metavar="FILE",
                   help="write one JSON object per completion (text, reasoning, token counts)")
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def _build_config(args: argparse.Namespace):
    from bhaskera.config import Config, load_config

    cfg = load_config(args.config) if args.config else Config()
    if args.model:
        cfg.model.name = args.model
    if args.trust_remote_code:
        cfg.model.trust_remote_code = True
    i = cfg.inference
    if args.backend:
        i.backend = args.backend
    if args.device:
        i.device = args.device
    if args.tp:
        i.vllm.tensor_parallel_size = args.tp
    for attr in ("max_new_tokens", "temperature", "top_p", "top_k", "seed", "system_prompt"):
        if getattr(args, attr) is not None:
            setattr(i, attr, getattr(args, attr))
    if args.greedy:
        i.do_sample = False
    if args.no_chat_template:
        i.chat_template = False
    return cfg


def _load_prompts(args, parser) -> List:
    if args.prompt is not None:
        return [args.prompt]
    path = Path(args.prompt_file)
    if not path.exists():
        parser.error(f"prompt file not found: {path}")
    if path.suffix == ".jsonl":
        prompts = []
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                prompts.append(row["messages"] if "messages" in row else row["prompt"])
    else:
        prompts = [ln for ln in path.read_text().splitlines() if ln.strip()]
    if not prompts:
        parser.error(f"no prompts in {path}")
    return prompts


def main(argv: Optional[List[str]] = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    prompts = _load_prompts(args, parser)
    cfg = _build_config(args)

    from bhaskera.inference import InferenceEngine

    engine = InferenceEngine(cfg).load()
    logger.info(f"{engine!r} | {len(prompts)} prompt(s)")

    t0 = time.perf_counter()
    gens = engine.generate(prompts)
    dt = time.perf_counter() - t0

    for k, (p, g) in enumerate(zip(prompts, gens)):
        if len(prompts) > 1:
            shown = p if isinstance(p, str) else p[-1].get("content", "")
            print(f"\n{SEP}\n[{k + 1}/{len(prompts)}] {shown[:80]}{'…' if len(shown) > 80 else ''}\n{SEP}")
        if g.reasoning and args.show_reasoning:
            print(f"<reasoning>\n{g.reasoning}\n</reasoning>\n")
        print(g.text if (g.text or not g.reasoning) else "(no answer — generation ended inside the reasoning block)")

    n_out = sum(g.completion_tokens for g in gens)
    n_in = sum(g.prompt_tokens for g in gens)
    print(f"\n{SEP}\nbackend={engine.backend_name} | {len(gens)} completion(s) | prompt {n_in} tok | "
          f"completion {n_out} tok | {dt:.2f}s | \033[1;32m{n_out / dt if dt > 0 else 0:.1f} tok/s\033[0m")
    if any(g.reasoning for g in gens) and not args.show_reasoning:
        print("(reasoning hidden — --show-reasoning to print it)")

    if args.output_file:
        with open(args.output_file, "w") as f:
            for g in gens:
                f.write(json.dumps({"text": g.text, "reasoning": g.reasoning, "raw": g.raw,
                                    "prompt_tokens": g.prompt_tokens,
                                    "completion_tokens": g.completion_tokens,
                                    "finish_reason": g.finish_reason}) + "\n")
        logger.info(f"wrote {args.output_file}")


if __name__ == "__main__":
    sys.exit(main())
