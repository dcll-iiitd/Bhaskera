"""
Render the README illustrations (hero / packing / MoE dispatch) as animated SVG.

    python docs/assets/make_illustrations.py

One visual language, taken from the banner (bhaskera-banner.webp): deep-navy
space, the sun's gold as the primary accent, cyan as the secondary, faint
stars and a sacred-geometry ring. Animations are slow SMIL loops; every
element's *resting* attributes are the finished picture, so renderers without
SMIL (or readers with reduced motion) still see a complete diagram.
"""
from __future__ import annotations

import math
import random
from html import escape
from pathlib import Path

HERE = Path(__file__).parent

BG0, BG1 = "#070d1c", "#101b35"      # navy gradient (banner sky)
LINE = "#25365c"                      # panel borders, connectors
TEXT, MUTED = "#f2f5fb", "#a9b5ce"
GOLD, AMBER = "#f6b73c", "#e8892b"   # the sun
CYAN, BLUE = "#59b8ff", "#2f7fd6"    # network glow
PALE = "#f9d48b"                      # light gold
PAD = "#1c2742"                       # padding cells
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
DOC_COLORS = [GOLD, CYAN, PALE, BLUE, AMBER]


def _defs(w, h, uid):
    return (f'<defs>'
            f'<linearGradient id="bg{uid}" x1="0" y1="0" x2="1" y2="1">'
            f'<stop offset="0" stop-color="{BG0}"/><stop offset="1" stop-color="{BG1}"/></linearGradient>'
            f'<radialGradient id="glow{uid}"><stop offset="0" stop-color="{GOLD}" stop-opacity="0.95"/>'
            f'<stop offset="1" stop-color="{GOLD}" stop-opacity="0"/></radialGradient>'
            f'<radialGradient id="cglow{uid}"><stop offset="0" stop-color="{CYAN}" stop-opacity="0.95"/>'
            f'<stop offset="1" stop-color="{CYAN}" stop-opacity="0"/></radialGradient>'
            f'<linearGradient id="sun{uid}" x1="0" y1="0" x2="1" y2="0">'
            f'<stop offset="0" stop-color="{PALE}"/><stop offset="0.5" stop-color="{GOLD}"/>'
            f'<stop offset="1" stop-color="{AMBER}"/></linearGradient>'
            f'<pattern id="hatch{uid}" width="6" height="6" patternUnits="userSpaceOnUse" '
            f'patternTransform="rotate(45)"><rect width="6" height="6" fill="{PAD}"/>'
            f'<line x1="0" y1="0" x2="0" y2="6" stroke="#2b3a5e" stroke-width="2"/></pattern>'
            f'</defs>')


def _backdrop(w, h, uid, seed):
    rnd = random.Random(seed)
    stars = "".join(
        f'<circle cx="{rnd.uniform(0, w):.0f}" cy="{rnd.uniform(0, h):.0f}" r="{rnd.choice([0.6, 0.8, 1.1])}" '
        f'fill="#cfd8ec" opacity="{rnd.uniform(0.15, 0.5):.2f}"/>' for _ in range(int(w * h / 4500)))
    cx, cy, r = w * 0.86, h * 0.2, min(w, h) * 0.32
    ring = "".join(
        f'<circle cx="{cx + r * 0.5 * math.cos(a):.1f}" cy="{cy + r * 0.5 * math.sin(a):.1f}" r="{r * 0.5:.1f}" '
        f'fill="none" stroke="{GOLD}" stroke-opacity="0.06"/>' for a in [i * math.pi / 3 for i in range(6)])
    return (f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="14" fill="url(#bg{uid})" '
            f'stroke="#2c3d63" stroke-width="1"/>{stars}'
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="none" stroke="{GOLD}" stroke-opacity="0.07"/>'
            f'{ring}')


def _svg(w, h, title, body, uid, seed):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="{FONT}" role="img" aria-label="{escape(title)}"><title>{escape(title)}</title>'
            + _defs(w, h, uid) + _backdrop(w, h, uid, seed) + body + "</svg>")


def _text(x, y, s, size=12, fill=TEXT, weight="400", anchor="start", extra=""):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
            f'text-anchor="{anchor}" {extra}>{escape(s)}</text>')


# ── hero: Data → Train → Export → Serve, weights flowing back ─────────────────
def hero() -> str:
    w, h, uid = 900, 250, "h"
    stages = [("Data", "tokenise · pack"), ("Train", "FSDP2 · MoE · LoRA"),
              ("Export", "original HF tensors"), ("Serve", "vLLM · weight sync")]
    bw, bh, y = 160, 62, 120
    xs = [60 + i * 205 for i in range(4)]
    parts = [_text(w / 2, 62, "Bhaskera", 40, f"url(#sun{uid})", "700", "middle",
                   'letter-spacing="6"'),
             _text(w / 2, 90, "Distributed fine-tuning for dense and Mixture-of-Experts LLMs · plain PyTorch",
                   13, MUTED, "400", "middle")]
    # connectors
    for a, b in zip(xs, xs[1:]):
        parts.append(f'<line x1="{a + bw}" y1="{y + bh / 2}" x2="{b}" y2="{y + bh / 2}" '
                     f'stroke="{LINE}" stroke-width="2"/>')
    # return path Serve → Train (weight sync)
    ry = y + bh + 26
    back = f"M{xs[3] + bw / 2},{y + bh} V{ry} H{xs[1] + bw / 2} V{y + bh}"
    parts.append(f'<path d="{back}" fill="none" stroke="{CYAN}" stroke-opacity="0.45" '
                 f'stroke-width="1.5" stroke-dasharray="4 4"/>')
    parts.append(_text((xs[1] + xs[3] + bw) / 2, ry + 16,
                       "RL-ready: trained weights stream straight into a running vLLM engine",
                       11, MUTED, "400", "middle"))
    for (name, sub), x in zip(stages, xs):
        accent = GOLD if name != "Serve" else CYAN
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="10" fill="#0c1529" '
                     f'stroke="{accent}" stroke-opacity="0.85" stroke-width="1.4"/>')
        parts.append(_text(x + bw / 2, y + 27, name, 16, accent, "600", "middle"))
        parts.append(_text(x + bw / 2, y + 47, sub, 11, MUTED, "400", "middle"))
    # forward pulse (gold) and return pulse (cyan)
    fwd = f"M{xs[0] + bw},{y + bh / 2} H{xs[3]}"
    parts.append(f'<circle r="9" fill="url(#glow{uid})" opacity="0"><animateMotion dur="5s" '
                 f'repeatCount="indefinite" path="{fwd}"/><animate attributeName="opacity" '
                 f'values="0;1;1;0" keyTimes="0;0.1;0.9;1" dur="5s" repeatCount="indefinite"/></circle>')
    parts.append(f'<circle r="7" fill="url(#cglow{uid})" opacity="0"><animateMotion dur="5s" begin="2.5s" '
                 f'repeatCount="indefinite" path="{back}"/><animate attributeName="opacity" '
                 f'values="0;1;1;0" keyTimes="0;0.1;0.9;1" dur="5s" begin="2.5s" repeatCount="indefinite"/></circle>')
    return _svg(w, h, "Data → Train → Export → Serve; trained weights flow back into vLLM",
                "".join(parts), uid, 7)


# ── packing: padded rows vs packed rows ────────────────────────────────────────
def packing() -> str:
    w, h, uid = 900, 350, "p"
    x0, unit, rh = 40, 21, 26
    width_units = 25
    parts = [_text(x0, 38, "Padded batch: one conversation per row", 14, TEXT, "600")]
    docs = [9, 14, 6, 11]
    for i, n in enumerate(docs):
        y = 52 + i * (rh + 6)
        parts.append(f'<rect x="{x0}" y="{y}" width="{width_units * unit}" height="{rh}" rx="5" '
                     f'fill="url(#hatch{uid})"/>')
        parts.append(f'<rect x="{x0}" y="{y}" width="{n * unit}" height="{rh}" rx="5" '
                     f'fill="{DOC_COLORS[i % 4]}" fill-opacity="0.9"/>')
    parts.append(_text(x0 + width_units * unit + 24, 100, "hatched = padding:", 12, MUTED))
    parts.append(_text(x0 + width_units * unit + 24, 118, "compute spent on nothing", 12, MUTED))

    yp = 236
    parts.append(_text(x0, yp - 18, "Bhaskera packing: whole conversations share a row, attention never crosses a boundary",
                       14, TEXT, "600"))
    rows = [[(1, 14), (2, 6), (4, 5)], [(0, 9), (3, 11), (4, 4)]]
    color = {0: GOLD, 1: CYAN, 2: PALE, 3: BLUE, 4: AMBER}
    for r, row in enumerate(rows):
        y = yp + r * (rh + 8)
        x = x0
        cu = [0]
        parts.append(f'<rect x="{x0}" y="{y}" width="{width_units * unit}" height="{rh}" rx="5" '
                     f'fill="url(#hatch{uid})"/>')
        for k, (d, n) in enumerate(row):
            delay = 0.35 * (r * 3 + k)
            parts.append(
                f'<rect x="{x}" y="{y}" width="{n * unit - 2}" height="{rh}" rx="5" fill="{color[d]}" '
                f'fill-opacity="0.9"><animate attributeName="fill-opacity" values="0;0;0.9;0.9" '
                f'keyTimes="0;{delay / 6:.3f};{(delay + 0.5) / 6:.3f};1" dur="6s" repeatCount="indefinite"/></rect>')
            x += n * unit
            cu.append(cu[-1] + n)
        parts.append(_text(x0 + width_units * unit + 24, y + 18, f"cu_seqlens = {cu}", 12, MUTED))
    parts.append(_text(x0, h - 18, "No padding · each document attends only to itself (FlashAttention varlen) · "
                       "checked at startup: cross-document gradient is exactly 0", 11.5, MUTED))
    return _svg(w, h, "Padded batches waste compute; Bhaskera packs whole conversations and keeps them isolated",
                "".join(parts), uid, 11)


# ── MoE: tokens in sequence order → sorted by expert → one grouped GEMM ───────
def moe() -> str:
    w, h, uid = 900, 330, "m"
    expert_of = [2, 3, 1, 2, 0, 2, 3, 1, 0, 3, 2, 0, 1, 0]   # router choice per token
    color = [GOLD, CYAN, PALE, BLUE]
    tok_w, gap = 46, 6
    x0, y_top, y_bot = 44, 66, 196
    parts = [_text(x0, 40, "Tokens in sequence order: the router picks an expert per token", 14, TEXT, "600"),
             _text(x0, y_bot - 26, "Sorted by expert once", 14, TEXT, "600")]
    order = sorted(range(len(expert_of)), key=lambda t: (expert_of[t], t))
    # group frames on the bottom row
    pos_bottom = {}
    x = x0
    for e in range(4):
        members = [t for t in order if expert_of[t] == e]
        gx = x
        for t in members:
            pos_bottom[t] = x
            x += tok_w + gap
        gw = x - gx - gap
        parts.append(f'<rect x="{gx - 5}" y="{y_bot - 5}" width="{gw + 10}" height="44" rx="9" fill="none" '
                     f'stroke="{color[e]}" stroke-opacity="0.75" stroke-width="1.3"/>')
        parts.append(_text(gx + gw / 2, y_bot + 58, f"expert {e}", 12,
                           "#8cc2f5" if color[e] == BLUE else color[e], "600", "middle"))
        x += 18
    total_w = x - 18 - x0
    parts.append(f'<rect x="{x0 - 14}" y="{y_bot - 14}" width="{total_w + 28}" height="62" rx="12" '
                 f'fill="none" stroke="{GOLD}" stroke-opacity="0.35" stroke-dasharray="5 4"/>')
    parts.append(_text(x0 + total_w + 14, y_bot - 20, "one torch._grouped_mm per projection", 11.5, MUTED, "400", "end"))
    for t, e in enumerate(expert_of):          # sequence order, always visible
        tx = x0 + t * (tok_w + gap)
        parts.append(f'<rect x="{tx}" y="{y_top}" width="{tok_w}" height="34" rx="7" fill="none" '
                     f'stroke="{color[e]}" stroke-opacity="0.9" stroke-width="1.4"/>')
        label = "#8cc2f5" if color[e] == BLUE else color[e]
        parts.append(_text(tx + tok_w / 2, y_top + 22, f"t{t}", 12, label, "600", "middle"))
    # tokens: rest at their sorted position; animate from sequence order down to it
    for t, e in enumerate(expert_of):
        sx = x0 + t * (tok_w + gap) - pos_bottom[t]
        sy = y_top - y_bot
        g = (f'<g transform="translate(0 0)"><animateTransform attributeName="transform" type="translate" '
             f'values="{sx} {sy};{sx} {sy};0 0;0 0" keyTimes="0;0.25;0.6;1" dur="6s" '
             f'repeatCount="indefinite" calcMode="spline" keySplines="0 0 1 1;0.4 0 0.2 1;0 0 1 1"/>'
             f'<rect x="{pos_bottom[t]}" y="{y_bot}" width="{tok_w}" height="34" rx="7" fill="{color[e]}" '
             f'fill-opacity="0.92"/>'
             + _text(pos_bottom[t] + tok_w / 2, y_bot + 22, f"t{t}", 12, BG0, "700", "middle") + "</g>")
        parts.append(g)
    parts.append(_text(x0, h - 18, "Instead of a Python loop over experts (one small matmul and a host sync each); "
                       "each block is verified against the model's own forward first", 11.5, MUTED))
    return _svg(w, h, "Tokens are sorted by expert once and run as one grouped GEMM instead of a loop over experts",
                "".join(parts), uid, 23)


def main() -> None:
    (HERE / "hero.svg").write_text(hero())
    (HERE / "packing.svg").write_text(packing())
    (HERE / "moe-dispatch.svg").write_text(moe())
    print("wrote hero.svg packing.svg moe-dispatch.svg")


if __name__ == "__main__":
    main()
