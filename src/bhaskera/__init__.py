"""Bhaskera — distributed fine-tuning for dense and MoE LLMs (FSDP2/DDP, LoRA, vLLM serving)."""
from __future__ import annotations

# Kept import-free: Ray pickles worker functions by module, and every heavy
# dependency is imported at its call site.
try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("bhaskera")
except PackageNotFoundError:          # running from a source tree without install
    __version__ = "0+unknown"
