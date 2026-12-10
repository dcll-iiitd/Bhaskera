"""
Render the README illustrations (pipeline / packing / MoE dispatch) as animated SVG, in a light and a dark variant.
    python docs/assets/make_illustrations.py
Look: sky blue, gold and white (navy and gold in dark mode), with a still dot lattice and a faint mandala,
shared with the charts through _theme.py. Animations are slow SMIL loops; every element's *resting*
attributes are the finished picture, so renderers without SMIL (or readers with reduced motion) still
see a complete diagram. Each card has a solid background, so it stays readable when GitHub shows the
variant that does not match the page theme.
"""
from __future__ import annotations
from html import escape
from pathlib import Path
from _theme import PAL, FONT, card_frame, dot_bg, mandala, css, ink_on, lum

HERE = Path(__file__).parent
EXTRA = {   # per-mode colours that are only used by these diagrams
    "light": dict(pale="#f3cf7a", amber="#cf8a1a"),
    "dark": dict(pale="#f9d48b", amber="#e8892b"),
}


def _t(mode):
    p = dict(PAL[mode])
    p.update(EXTRA[mode])
    return p


def _defs(p, uid):
    return (f'<defs>'
            f'<radialGradient id="glow{uid}"><stop offset="0" stop-color="{p["gold"]}" stop-opacity="0.95"/>'
            f'<stop offset="1" stop-color="{p["gold"]}" stop-opacity="0"/></radialGradient>'
            f'<radialGradient id="cglow{uid}"><stop offset="0" stop-color="{p["sky"]}" stop-opacity="0.95"/>'
            f'<stop offset="1" stop-color="{p["sky"]}" stop-opacity="0"/></radialGradient>'
            f'<linearGradient id="sun{uid}" x1="0" y1="0" x2="1" y2="0">'
            f'<stop offset="0" stop-color="{p["skyd"]}"/><stop offset="0.55" stop-color="{p["gold"]}"/>'
            f'<stop offset="1" stop-color="{p["amber"]}"/></linearGradient>'
            f'<pattern id="hatch{uid}" width="6" height="6" patternUnits="userSpaceOnUse" '
            f'patternTransform="rotate(45)"><rect width="6" height="6" fill="{p["pad"]}"/>'
            f'<line x1="0" y1="0" x2="0" y2="6" stroke="{p["hatch"]}" stroke-width="2"/></pattern>'
            f'</defs>')


def _backdrop(p, w, h, uid):
    corner = (f'<clipPath id="cc{uid}"><rect x="2" y="2" width="{w - 4}" height="{h - 4}" rx="19"/></clipPath>'
              f'<g clip-path="url(#cc{uid})"><g class="still" transform="translate({w - 70} 8) scale(.4)" opacity=".45">{mandala("mm" + uid)}</g></g>')
    return card_frame(w, h, p, uid) + dot_bg(w, h, p, "dt" + uid, opacity=".14" if lum(p["bg0"]) > .5 else ".22") + corner


def _svg(p, w, h, title, body, uid):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="{FONT}" role="img" aria-label="{escape(title)}"><title>{escape(title)}</title>'
            + css(p, ".still .sp1,.still .sp2,.still .sp3{animation:none}") + _defs(p, uid) + _backdrop(p, w, h, uid) + body + "</svg>")


def _text(x, y, s, size=12, fill="#000", weight="400", anchor="start", extra=""):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
            f'text-anchor="{anchor}" {extra}>{escape(s)}</text>')


# ── hero: Data → Train → Export → Serve, weights flowing back ─────────────────
def hero(mode) -> str:
    p = _t(mode)
    w, h, uid = 900, 250, "h"
    stages = [("Data", "tokenise · pack"), ("Train", "FSDP2 · MoE · LoRA"),
              ("Export", "original HF tensors"), ("Serve", "vLLM · weight sync")]
    bw, bh, y = 160, 62, 120
    xs = [60 + i * 205 for i in range(4)]
    parts = [_text(w / 2, 62, "Bhaskera", 40, f"url(#sun{uid})", "700", "middle", 'letter-spacing="6"'),
             _text(w / 2, 90, "Distributed fine-tuning for dense and Mixture-of-Experts LLMs · plain PyTorch",
                   13, p["muted"], "400", "middle")]
    for a, b in zip(xs, xs[1:]):                                   # connectors
        parts.append(f'<line x1="{a + bw}" y1="{y + bh / 2}" x2="{b}" y2="{y + bh / 2}" stroke="{p["line"]}" stroke-width="2"/>')
    ry = y + bh + 26                                               # return path Serve → Train (weight sync)
    back = f"M{xs[3] + bw / 2},{y + bh} V{ry} H{xs[1] + bw / 2} V{y + bh}"
    parts.append(f'<path d="{back}" fill="none" stroke="{p["skyd"]}" stroke-opacity="0.6" stroke-width="1.5" stroke-dasharray="4 4"/>')
    parts.append(_text((xs[1] + xs[3] + bw) / 2, ry + 16,
                       "RL-ready: trained weights stream straight into a running vLLM engine", 11, p["muted"], "400", "middle"))
    for (name, sub), x in zip(stages, xs):
        accent, label = (p["gold"], p["goldd"]) if name != "Serve" else (p["sky"], p["skyd"])
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="10" fill="{p["card"]}" stroke="{accent}" stroke-width="1.6"/>')
        parts.append(_text(x + bw / 2, y + 27, name, 16, label, "600", "middle"))
        parts.append(_text(x + bw / 2, y + 47, sub, 11, p["muted"], "400", "middle"))
    fwd = f"M{xs[0] + bw},{y + bh / 2} H{xs[3]}"                   # forward pulse (gold) and return pulse (sky)
    parts.append(f'<circle r="9" fill="url(#glow{uid})" opacity="0"><animateMotion dur="5s" repeatCount="indefinite" path="{fwd}"/>'
                 f'<animate attributeName="opacity" values="0;1;1;0" keyTimes="0;0.1;0.9;1" dur="5s" repeatCount="indefinite"/></circle>')
    parts.append(f'<circle r="7" fill="url(#cglow{uid})" opacity="0"><animateMotion dur="5s" begin="2.5s" repeatCount="indefinite" path="{back}"/>'
                 f'<animate attributeName="opacity" values="0;1;1;0" keyTimes="0;0.1;0.9;1" dur="5s" begin="2.5s" repeatCount="indefinite"/></circle>')
    return _svg(p, w, h, "Data → Train → Export → Serve; trained weights flow back into vLLM", "".join(parts), uid)


# ── packing: padded rows vs packed rows ────────────────────────────────────────
def packing(mode) -> str:
    p = _t(mode)
    w, h, uid = 900, 350, "p"
    x0, unit, rh = 40, 21, 26
    width_units = 25
    doc = [p["gold"], p["sky"], p["pale"], p["indigo"], p["peacock"]]
    parts = [_text(x0, 38, "Padded batch: one conversation per row", 14, p["ink"], "600")]
    for i, n in enumerate([9, 14, 6, 11]):
        y = 52 + i * (rh + 6)
        parts.append(f'<rect x="{x0}" y="{y}" width="{width_units * unit}" height="{rh}" rx="5" fill="url(#hatch{uid})"/>')
        parts.append(f'<rect x="{x0}" y="{y}" width="{n * unit}" height="{rh}" rx="5" fill="{doc[i % 4]}" fill-opacity="0.9"/>')
    parts.append(_text(x0 + width_units * unit + 24, 100, "hatched = padding:", 12, p["muted"]))
    parts.append(_text(x0 + width_units * unit + 24, 118, "compute spent on nothing", 12, p["muted"]))
    yp = 236
    parts.append(_text(x0, yp - 18, "Bhaskera packing: whole conversations share a row, attention never crosses a boundary", 14, p["ink"], "600"))
    rows = [[(1, 14), (2, 6), (4, 5)], [(0, 9), (3, 11), (4, 4)]]
    for r, row in enumerate(rows):
        y = yp + r * (rh + 8)
        x = x0
        cu = [0]
        parts.append(f'<rect x="{x0}" y="{y}" width="{width_units * unit}" height="{rh}" rx="5" fill="url(#hatch{uid})"/>')
        for k, (d, n) in enumerate(row):
            delay = 0.35 * (r * 3 + k)
            parts.append(
                f'<rect x="{x}" y="{y}" width="{n * unit - 2}" height="{rh}" rx="5" fill="{doc[d]}" fill-opacity="0.9">'
                f'<animate attributeName="fill-opacity" values="0;0;0.9;0.9" keyTimes="0;{delay / 6:.3f};{(delay + 0.5) / 6:.3f};1" dur="6s" repeatCount="indefinite"/></rect>')
            x += n * unit
            cu.append(cu[-1] + n)
        parts.append(_text(x0 + width_units * unit + 24, y + 18, f"cu_seqlens = {cu}", 12, p["muted"]))
    parts.append(_text(x0, h - 18, "No padding · each document attends only to itself (FlashAttention varlen) · "
                       "checked at startup: cross-document gradient is exactly 0", 11.5, p["muted"]))
    return _svg(p, w, h, "Padded batches waste compute; Bhaskera packs whole conversations and keeps them isolated", "".join(parts), uid)


# ── MoE: tokens in sequence order → sorted by expert → one grouped GEMM ───────
def moe(mode) -> str:
    p = _t(mode)
    w, h, uid = 900, 330, "m"
    expert_of = [2, 3, 1, 2, 0, 2, 3, 1, 0, 3, 2, 0, 1, 0]   # router choice per token
    color = [p["gold"], p["sky"], p["pale"], p["indigo"]]
    label = [p["goldd"], p["skyd"], p["goldd"], p["indigo"]]   # text colours that stay readable on the card
    tok_w, gap = 46, 6
    x0, y_top, y_bot = 44, 66, 196
    parts = [_text(x0, 40, "Tokens in sequence order: the router picks an expert per token", 14, p["ink"], "600"),
             _text(x0, y_bot - 26, "Sorted by expert once", 14, p["ink"], "600")]
    order = sorted(range(len(expert_of)), key=lambda t: (expert_of[t], t))
    pos_bottom = {}
    x = x0
    for e in range(4):                                           # group frames on the bottom row
        members = [t for t in order if expert_of[t] == e]
        gx = x
        for t in members:
            pos_bottom[t] = x
            x += tok_w + gap
        gw = x - gx - gap
        parts.append(f'<rect x="{gx - 5}" y="{y_bot - 5}" width="{gw + 10}" height="44" rx="9" fill="none" stroke="{color[e]}" stroke-opacity="0.85" stroke-width="1.5"/>')
        parts.append(_text(gx + gw / 2, y_bot + 58, f"expert {e}", 12, label[e], "600", "middle"))
        x += 18
    total_w = x - 18 - x0
    parts.append(f'<rect x="{x0 - 14}" y="{y_bot - 14}" width="{total_w + 28}" height="62" rx="12" fill="none" stroke="{p["gold"]}" stroke-opacity="0.5" stroke-dasharray="5 4"/>')
    parts.append(_text(x0 + total_w + 14, y_bot - 20, "one torch._grouped_mm per projection", 11.5, p["muted"], "400", "end"))
    for t, e in enumerate(expert_of):                            # sequence order, always visible
        tx = x0 + t * (tok_w + gap)
        parts.append(f'<rect x="{tx}" y="{y_top}" width="{tok_w}" height="34" rx="7" fill="{p["card"]}" stroke="{color[e]}" stroke-opacity="0.95" stroke-width="1.6"/>')
        parts.append(_text(tx + tok_w / 2, y_top + 22, f"t{t}", 12, label[e], "600", "middle"))
    for t, e in enumerate(expert_of):                            # tokens rest at their sorted position; animate from sequence order down to it
        sx = x0 + t * (tok_w + gap) - pos_bottom[t]
        sy = y_top - y_bot
        g = (f'<g transform="translate(0 0)"><animateTransform attributeName="transform" type="translate" '
             f'values="{sx} {sy};{sx} {sy};0 0;0 0" keyTimes="0;0.25;0.6;1" dur="6s" repeatCount="indefinite" calcMode="spline" keySplines="0 0 1 1;0.4 0 0.2 1;0 0 1 1"/>'
             f'<rect x="{pos_bottom[t]}" y="{y_bot}" width="{tok_w}" height="34" rx="7" fill="{color[e]}" fill-opacity="0.92"/>'
             + _text(pos_bottom[t] + tok_w / 2, y_bot + 22, f"t{t}", 12, ink_on(color[e], p["ink"] if mode == "light" else "#04112a"), "700", "middle") + "</g>")
        parts.append(g)
    parts.append(_text(x0, h - 18, "Instead of a Python loop over experts (one small matmul and a host sync each); "
                       "each block is verified against the model's own forward first", 11.5, p["muted"]))
    return _svg(p, w, h, "Tokens are sorted by expert once and run as one grouped GEMM instead of a loop over experts", "".join(parts), uid)


def main() -> None:
    names = []
    for mode in PAL:
        for name, fn in (("hero", hero), ("packing", packing), ("moe-dispatch", moe)):
            (HERE / f"{name}-{mode}.svg").write_text(fn(mode))
            names.append(f"{name}-{mode}.svg")
    print("wrote", " ".join(sorted(names)))


if __name__ == "__main__":
    main()
