"""
bhaskera.inference.text
=======================
Backend-independent prompt rendering and output parsing, so vLLM and the
HF fallback see byte-identical prompts and return identically shaped text.

Nothing here knows a model name: chat formatting comes from the tokenizer's
own chat template, and reasoning blocks are recognised from think-style
tags the tokenizer itself defines.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Union

Prompt = Union[str, Sequence[dict]]

_THINK_PAIR = re.compile(r"^<(\w*think\w*)>$", re.IGNORECASE)


@dataclass
class Generation:
    """One completion."""
    text: str                         # the answer (reasoning removed when split)
    reasoning: Optional[str] = None   # content of the think block, if any
    raw: str = ""                     # full decoded completion
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: Optional[str] = None
    extra: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return self.text


def render_prompt_ids(tokenizer: Any, prompt: Prompt, *, use_chat_template: bool,
                      system_prompt: Optional[str]) -> list[int]:
    """
    Token ids for one prompt. A string is wrapped as a user turn (plus the
    optional system turn) and rendered with the tokenizer's chat template
    when it has one; a message list is rendered as given. Rendering to text
    and encoding without special tokens avoids a doubled BOS.
    """
    template = use_chat_template and bool(getattr(tokenizer, "chat_template", None))
    if isinstance(prompt, str) and not template:
        return tokenizer.encode(prompt, add_special_tokens=True)
    if isinstance(prompt, str):
        messages = ([{"role": "system", "content": system_prompt}] if system_prompt else [])
        messages.append({"role": "user", "content": prompt})
    else:
        messages = list(prompt)
        if not template:
            raise ValueError("message-list prompts need a tokenizer with a chat template")
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def think_tags(tokenizer: Any) -> Optional[tuple[str, str]]:
    """(open, close) think-style tag pair defined in the tokenizer's vocabulary."""
    names: set[str] = set()
    for attr in ("added_tokens_decoder",):
        dec = getattr(tokenizer, attr, None) or {}
        names.update(str(getattr(t, "content", t)) for t in dec.values())
    try:
        names.update(tokenizer.get_added_vocab().keys())
    except Exception:
        pass
    for n in sorted(names):
        m = _THINK_PAIR.match(n)
        if m and f"</{m.group(1)}>" in names:
            return n, f"</{m.group(1)}>"
    return None


def strip_special(text: str, tokenizer: Any, keep: Sequence[str] = ()) -> str:
    """Remove special-token strings (EOS, PAD, turn markers) except ``keep``."""
    for tok in getattr(tokenizer, "all_special_tokens", []) or []:
        if tok and tok not in keep:
            text = text.replace(tok, "")
    return text


def split_reasoning(raw: str, tags: Optional[tuple[str, str]]) -> tuple[str, Optional[str]]:
    """
    (answer, reasoning). Splits on the closing tag only, since many chat
    templates put the opening tag in the prompt; an unterminated block
    (generation cut off mid-thought) is all reasoning.
    """
    if not tags:
        return raw.strip(), None
    open_t, close_t = tags
    if close_t in raw:
        reasoning, answer = raw.split(close_t, 1)
        return answer.strip(), reasoning.replace(open_t, "").strip()
    if raw.lstrip().startswith(open_t):
        return "", raw.replace(open_t, "").strip()
    return raw.strip(), None
