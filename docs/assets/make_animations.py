"""
Generate the animated SVGs used in README.md (pure SVG + SMIL; GitHub renders
them inline). Illustrations only — no measured data is drawn here.

    python docs/assets/make_animations.py
"""
from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent
FONT = "font-family=\"-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif\""
MUTED = "#8b949e"          # readable on GitHub light and dark backgrounds
PALETTE = ["#3b82f6", "#f59e0b", "#10b981", "#ec4899", "#8b5cf6", "#14b8a6", "#ef4444", "#eab308"]


def _svg(w: int, h: int, body: str, title: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'role="img" aria-label="{title}"><title>{title}</title>\n{body}\n</svg>\n')


def _anim(attr: str, values: str, key_times: str, dur: float, extra: str = "") -> str:
    return (f'<animate attributeName="{attr}" values="{values}" keyTimes="{key_times}" '
            f'dur="{dur}s" repeatCount="indefinite" {extra}/>')


def _move(values: str, key_times: str, dur: float) -> str:
    return (f'<animateTransform attributeName="transform" type="translate" values="{values}" '
            f'keyTimes="{key_times}" dur="{dur}s" repeatCount="indefinite" '
            f'calcMode="spline" keySplines="{";".join(["0.4 0 0.2 1"] * (len(values.split(";")) - 1))}"/>')


# --------------------------------------------------------------------- hero
def hero() -> str:
    W, H = 900, 230
    stages = [("Data", "tokenise · pack"), ("Train", "FSDP2 · MoE · LoRA"), ("Export", "original HF tensors"), ("Serve", "vLLM · weight sync")]
    x0, gap, bw, bh, by = 70, 205, 150, 62, 128
    b = [
        '<defs>',
        '<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#0d1117"/><stop offset="1" stop-color="#161b22"/></linearGradient>',
        '<linearGradient id="word" x1="0" y1="0" x2="1" y2="0">'
        '<stop offset="0" stop-color="#76b900"/><stop offset="0.5" stop-color="#3b82f6"/><stop offset="1" stop-color="#8b5cf6"/>'
        + _anim("x1", "0;-1;0", "0;0.5;1", 8) + _anim("x2", "1;2;1", "0;0.5;1", 8) + '</linearGradient>',
        '<filter id="glow"><feGaussianBlur stdDeviation="3" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>',
        '</defs>',
        f'<rect width="{W}" height="{H}" rx="18" fill="url(#bg)"/>',
        f'<text x="{W/2}" y="70" text-anchor="middle" {FONT} font-size="50" font-weight="800" fill="url(#word)" letter-spacing="3">Bhaskera</text>',
        f'<text x="{W/2}" y="100" text-anchor="middle" {FONT} font-size="15" fill="#c9d1d9">Distributed fine-tuning for dense &amp; Mixture-of-Experts LLMs · plain PyTorch</text>',
    ]
    for i, (name, sub) in enumerate(stages):
        x = x0 + i * gap
        c = PALETTE[[2, 0, 4, 1][i]]
        b.append(f'<rect x="{x}" y="{by}" width="{bw}" height="{bh}" rx="12" fill="#0d1117" stroke="{c}" stroke-width="2">'
                 + _anim("stroke-opacity", "0.35;1;0.35", "0;0.5;1", 4, f'begin="{i * 0.6}s"') + '</rect>')
        b.append(f'<text x="{x + bw/2}" y="{by + 27}" text-anchor="middle" {FONT} font-size="17" font-weight="700" fill="{c}">{name}</text>')
        b.append(f'<text x="{x + bw/2}" y="{by + 47}" text-anchor="middle" {FONT} font-size="11.5" fill="#8b949e">{sub}</text>')
        if i < len(stages) - 1:
            ax, ay = x + bw + 6, by + bh / 2
            b.append(f'<line x1="{ax}" y1="{ay}" x2="{ax + gap - bw - 12}" y2="{ay}" stroke="#30363d" stroke-width="2"/>')
            for k in range(3):  # packets flowing along the edge
                b.append(f'<circle r="4" cx="{ax}" cy="{ay}" opacity="0" fill="{c}" filter="url(#glow)">'
                         + _anim("cx", f"{ax};{ax + gap - bw - 12}", "0;1", 1.8, f'begin="{k * 0.6 + i * 0.3}s"')
                         + _anim("opacity", "0;1;1;0", "0;0.15;0.85;1", 1.8, f'begin="{k * 0.6 + i * 0.3}s"') + '</circle>')
    # weight-sync loop back from Serve to Train
    sx, tx, ly = x0 + 3 * gap + bw / 2, x0 + gap + bw / 2, by + bh + 22
    b.append(f'<path d="M{sx},{by + bh} V{ly} H{tx} V{by + bh}" fill="none" stroke="#30363d" stroke-width="1.5" stroke-dasharray="5 5">'
             + _anim("stroke-dashoffset", "0;-20", "0;1", 1.2) + '</path>')
    b.append(f'<text x="{(sx + tx)/2}" y="{ly - 5}" text-anchor="middle" {FONT} font-size="11" fill="#8b949e">RL-ready: trained weights flow back into a running vLLM engine</text>')
    return _svg(W, H, "\n".join(b), "Bhaskera: data, train, export, serve")


# ------------------------------------------------------------------ packing
def packing() -> str:
    W, H, cell, cap = 860, 330, 22, 24
    X = 40
    docs = {"A": 9, "B": 14, "C": 6, "D": 11}
    color = {"A": PALETTE[0], "B": PALETTE[1], "C": PALETTE[2], "D": PALETTE[3], "E": PALETTE[4], "F": PALETTE[5]}
    pad_rows = ["A", "B", "C", "D"]
    yA, yB, rh = 52, 230, 26
    b = ['<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
         f'<line x1="0" y1="0" x2="0" y2="6" stroke="{MUTED}" stroke-width="2" opacity="0.45"/></pattern></defs>',
         f'<text x="{X}" y="30" {FONT} font-size="15" font-weight="700" fill="{MUTED}">Padded batch — one conversation per row</text>',
         f'<text x="{X}" y="{yB - 22}" {FONT} font-size="15" font-weight="700" fill="{MUTED}">Bhaskera packing — whole conversations share a row, attention never crosses a boundary</text>']
    pos_a = {}
    for r, d in enumerate(pad_rows):
        y = yA + r * (rh + 6)
        L = docs[d]
        pos_a[d] = (X, y)
        b.append(f'<rect x="{X}" y="{y}" width="{L * cell}" height="{rh}" rx="5" fill="{color[d]}" opacity="0.9"/>')
        b.append(f'<rect x="{X + L * cell + 2}" y="{y}" width="{(cap - L) * cell - 2}" height="{rh}" rx="5" fill="url(#hatch)" stroke="{MUTED}" stroke-opacity="0.35"/>')
    b.append(f'<text x="{X + cap * cell + 18}" y="{yA + 2 * (rh + 6) - 6}" {FONT} font-size="13" fill="{MUTED}">hatched = padding:</text>')
    b.append(f'<text x="{X + cap * cell + 18}" y="{yA + 2 * (rh + 6) + 12}" {FONT} font-size="13" fill="{MUTED}">compute spent on nothing</text>')
    rows_b = [[("B", 14), ("C", 6), ("E", 4)], [("A", 9), ("D", 11), ("F", 4)]]
    dur = 9
    for r, row in enumerate(rows_b):
        y = yB + r * (rh + 10)
        x = X
        cu = [0]
        for d, L in row:
            if d in pos_a:
                dx, dy = pos_a[d][0] - x, pos_a[d][1] - y
                mv = _move(f"{dx},{dy};{dx},{dy};0,0;0,0", "0;0.12;0.42;1", dur)
                op = ""
            else:
                mv = ""
                op = _anim("opacity", "0;0;0.9;0.9", "0;0.38;0.48;1", dur)
            b.append(f'<g><rect x="{x}" y="{y}" width="{L * cell - 2}" height="{rh}" rx="5" fill="{color[d]}" opacity="0.9">{op}</rect>{mv}</g>')
            # isolation bracket over each document (appears after packing)
            b.append(f'<path d="M{x + 3},{y - 3} q{(L * cell - 8) / 2},-12 {L * cell - 8},0" fill="none" stroke="{color[d]}" stroke-width="1.8" opacity="0">'
                     + _anim("opacity", "0;0;1;1;0", "0;0.48;0.56;0.92;1", dur) + '</path>')
            x += L * cell
            cu.append(cu[-1] + L)
        b.append(f'<text x="{X + cap * cell + 18}" y="{y + 18}" {FONT} font-size="13" fill="{MUTED}" opacity="0">cu_seqlens = {cu}'
                 + _anim("opacity", "0;0;1;1;0", "0;0.5;0.6;0.92;1", dur) + '</text>')
    b.append(f'<text x="{X}" y="{H - 12}" {FONT} font-size="12" fill="{MUTED}" opacity="0">no padding · each document attends only to itself (FlashAttention varlen) · verified at startup: cross-document gradient = 0'
             + _anim("opacity", "0;0;1;1;0", "0;0.58;0.66;0.92;1", dur) + '</text>')
    return _svg(W, H, "\n".join(b), "Padded batches versus Bhaskera's document-isolated packing")


# --------------------------------------------------------------- MoE dispatch
def moe() -> str:
    W, H = 860, 300
    experts = [2, 0, 3, 1, 0, 2, 2, 3, 1, 0, 3, 1, 2, 0]      # router choice per token (top-1 shown)
    ecol = [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3]]
    s, g = 34, 8
    X, y1, y2, dur = 60, 70, 190, 8
    order = sorted(range(len(experts)), key=lambda i: (experts[i], i))
    group_gap = 22
    slot_x = {}
    x = X
    prev = None
    for i in order:
        if prev is not None and experts[i] != prev:
            x += group_gap
        slot_x[i] = x
        x += s + g
        prev = experts[i]
    b = [f'<text x="{X}" y="40" {FONT} font-size="15" font-weight="700" fill="{MUTED}">Tokens in sequence order — the router picks experts per token</text>',
         f'<text x="{X}" y="{y2 - 30}" {FONT} font-size="15" font-weight="700" fill="{MUTED}" opacity="0">Sorted by expert once → one grouped GEMM per projection'
         + _anim("opacity", "0;0;1;1;0", "0;0.35;0.45;0.92;1", dur) + '</text>']
    for i, e in enumerate(experts):
        x_from = X + i * (s + g)
        dx, dy = x_from - slot_x[i], y1 - y2
        b.append(f'<g><rect x="{slot_x[i]}" y="{y2}" width="{s}" height="{s}" rx="7" fill="{ecol[e]}"/>'
                 f'<text x="{slot_x[i] + s/2}" y="{y2 + s/2 + 5}" text-anchor="middle" {FONT} font-size="12" font-weight="700" fill="#ffffff">t{i}</text>'
                 + _move(f"{dx},{dy};{dx},{dy};0,0;0,0", "0;0.15;0.4;1", dur) + '</g>')
    # expert group boxes + labels
    for e in range(4):
        xs = [slot_x[i] for i in order if experts[i] == e]
        x0, x1 = min(xs) - 5, max(xs) + s + 5
        b.append(f'<rect x="{x0}" y="{y2 - 6}" width="{x1 - x0}" height="{s + 12}" rx="10" fill="none" stroke="{ecol[e]}" stroke-width="2" opacity="0">'
                 + _anim("opacity", "0;0;1;1;0", "0;0.42;0.5;0.92;1", dur) + '</rect>')
        b.append(f'<text x="{(x0 + x1)/2}" y="{y2 + s + 26}" text-anchor="middle" {FONT} font-size="13" font-weight="600" fill="{ecol[e]}" opacity="0">expert {e}'
                 + _anim("opacity", "0;0;1;1;0", "0;0.45;0.53;0.92;1", dur) + '</text>')
    xa, xb = slot_x[order[0]] - 12, slot_x[order[-1]] + s + 12
    b.append(f'<rect x="{xa}" y="{y2 - 14}" width="{xb - xa}" height="{s + 28}" rx="14" fill="none" stroke="#76b900" stroke-width="2.5" stroke-dasharray="7 5" opacity="0">'
             + _anim("opacity", "0;0;1;1;0", "0;0.55;0.63;0.92;1", dur)
             + _anim("stroke-dashoffset", "0;-24", "0;1", 1.5) + '</rect>')
    b.append(f'<text x="{X}" y="{H - 14}" {FONT} font-size="12" fill="{MUTED}" opacity="0">replaces a Python loop over experts · torch._grouped_mm · checked against the model\'s own MoE block'
             + _anim("opacity", "0;0;1;1;0", "0;0.6;0.68;0.92;1", dur) + '</text>')
    return _svg(W, H, "\n".join(b), "MoE tokens sorted by expert and run as one grouped GEMM")


if __name__ == "__main__":
    for name, fn in [("hero.svg", hero), ("packing.svg", packing), ("moe-dispatch.svg", moe)]:
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)

