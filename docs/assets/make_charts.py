"""
Render the README benchmark charts (light + dark SVG) from benchmarks.json.
    python docs/assets/make_charts.py
Numbers come only from docs/assets/benchmarks.json, which mirrors the tables in
docs/BENCHMARKS.md (medians of logged runs). The README shows each chart with
<picture> so GitHub picks the variant matching the reader's theme; the tables
next to the charts are the accessible table view.

Look: sky blue, gold and white (navy and gold in dark mode), shared with the other
README artwork through _theme.py. In the two-series chart the model's own loop is sky
blue and Bhaskera's grouped GEMM is gold, with the speed-up written next to each pair.
"""
from __future__ import annotations
import json
from html import escape
from pathlib import Path
from _theme import PAL, FONT, MONO, card_frame, dot_bg, mandala, css, f1

HERE = Path(__file__).parent
W = 880
LABEL_W = 290          # left column for row labels
RIGHT_PAD = 150        # room for value labels after the longest bar
BAR_H = 16
GAP = 2                # surface gap between touching bars
GROUP_GAP = 14
RADIUS = 4             # rounded data end


def _fmt(v: float) -> str:
    return f"{v:,.0f}"


def _ticks(vmax: float) -> list[float]:
    for step in (5_000, 10_000, 20_000, 25_000, 50_000):
        if vmax / step <= 6:
            return [i * step for i in range(int(vmax // step) + 2)]
    return [0, vmax]


def _bar(x0, y, w, h, fill, tip):
    """Horizontal bar anchored at x0, rounded only at the data end."""
    r = min(RADIUS, w / 2, h / 2)
    x1 = x0 + w
    d = (f"M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} "
         f"V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z")
    return f'<path d="{d}" fill="{fill}"><title>{escape(tip)}</title></path>'


def _frame(p, title, subtitle, body, height, scale_max, x_label, uid):
    plot_w = W - LABEL_W - RIGHT_PAD
    grid = []
    for v in _ticks(scale_max):
        if v > scale_max * 1.001:
            break
        x = LABEL_W + plot_w * v / scale_max
        grid.append(f'<line x1="{x:.1f}" y1="76" x2="{x:.1f}" y2="{height - 44}" stroke="{p["grid"]}" stroke-width="1"/>')
        lab = "0" if v == 0 else f"{v / 1000:,.0f}k"
        grid.append(f'<text x="{x:.1f}" y="{height - 28}" fill="{p["muted"]}" font-size="11" text-anchor="middle">{lab}</text>')
    grid.append(f'<text x="{LABEL_W + plot_w / 2:.1f}" y="{height - 12}" fill="{p["muted"]}" font-size="11" text-anchor="middle">{escape(x_label)}</text>')
    # a faint, still mandala in the top-right corner, clipped to the card
    corner = (f'<clipPath id="{uid}c"><rect x="2" y="2" width="{W - 4}" height="{height - 4}" rx="19"/></clipPath>'
              f'<g clip-path="url(#{uid}c)"><g class="still" transform="translate({W - 52} -6) scale(.36)" opacity=".5">{mandala(uid + "m")}</g></g>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{height}" viewBox="0 0 {W} {height}" '
            f'font-family="{FONT}" role="img" aria-label="{escape(title)}"><title>{escape(title)}</title>'
            + css(p, ".still .sp1,.still .sp2,.still .sp3{animation:none}")
            # Solid card: readable even when GitHub shows the variant that does not
            # match the page theme (<picture> follows the OS setting, not GitHub's).
            + card_frame(W, height, p, uid) + dot_bg(W, height, p, uid + "d") + corner
            + f'<rect x="18" y="19" width="8" height="8" fill="{p["gold"]}" transform="rotate(45 22 23)"/>'
            f'<text x="36" y="28" fill="{p["ink"]}" font-size="16" font-weight="600">{escape(title)}</text>'
            f'<text x="36" y="48" fill="{p["muted"]}" font-size="12">{escape(subtitle)}</text>'
            + "".join(grid) + body + "</svg>")


def moe_chart(p, rows, meta):
    vmax = max(max(r["native"], r["grouped"]) for r in rows) * 1.05
    plot_w = W - LABEL_W - RIGHT_PAD
    y = 94
    parts = []
    series = (("grouped", p["gold"], meta["grouped_label"]), ("native", p["sky"], meta["native_label"]))
    # legend (two series): swatch + text-token label
    lx = LABEL_W
    for _, color, name in series:
        parts.append(f'<rect x="{lx}" y="62" width="10" height="10" rx="2" fill="{color}"/>'
                     f'<text x="{lx + 15}" y="71" fill="{p["ink"]}" font-size="12">{escape(name)}</text>')
        lx += 34 + int(7.2 * len(name))
    for r in rows:
        parts.append(f'<text x="{LABEL_W - 12}" y="{y + BAR_H + 4}" fill="{p["ink"]}" font-size="12.5" text-anchor="end">{escape(r["label"])}</text>')
        parts.append(f'<text x="{LABEL_W - 12}" y="{y + BAR_H + 19}" fill="{p["muted"]}" font-size="11" text-anchor="end">{escape(r["setup"])}</text>')
        for i, (key, color, _) in enumerate(series):
            v = r[key]
            w = plot_w * v / vmax
            yy = y + i * (BAR_H + GAP)
            tip = f'{r["label"]} · {r["setup"]} · {meta[key + "_label"]}: {_fmt(v)} tok/s'
            parts.append(_bar(LABEL_W, yy, w, BAR_H, color, tip))
            txt = f"{_fmt(v)}"
            if key == "grouped":
                txt += f'  ·  {r["grouped"] / r["native"]:.1f}× faster'
            weight = "600" if key == "grouped" else "400"
            parts.append(f'<text x="{LABEL_W + w + 6:.1f}" y="{yy + BAR_H - 4}" fill="{p["ink"]}" font-size="11.5" font-weight="{weight}">{escape(txt)}</text>')
        y += 2 * BAR_H + GAP + GROUP_GAP
    height = y + 44
    return _frame(p, meta["title"], meta["subtitle"], "".join(parts), height, vmax, meta["x_label"], "mc")


def single_chart(p, rows, meta, uid):
    vmax = max(r["value"] for r in rows) * 1.05
    plot_w = W - LABEL_W - RIGHT_PAD
    y = 76
    parts = [f'<defs><linearGradient id="{uid}g" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{p["sky"]}"/><stop offset="1" stop-color="{p["skyd"]}"/></linearGradient></defs>']
    for r in rows:
        w = plot_w * r["value"] / vmax
        parts.append(f'<text x="{LABEL_W - 12}" y="{y + BAR_H - 3}" fill="{p["ink"]}" font-size="12.5" text-anchor="end">{escape(r["label"])}</text>')
        tip = f'{r["label"]}: {_fmt(r["value"])} tok/s' + (f' · {r["note"]}' if r.get("note") else "")
        parts.append(_bar(LABEL_W, y, w, BAR_H + 2, f"url(#{uid}g)", tip))
        txt = _fmt(r["value"]) + (f'  ·  {r["note"]}' if r.get("note") else "")
        parts.append(f'<text x="{LABEL_W + w + 6:.1f}" y="{y + BAR_H - 3}" fill="{p["ink"]}" font-size="11.5">{escape(txt)}</text>')
        y += BAR_H + 2 + 10
    height = y + 50
    return _frame(p, meta["title"], meta["subtitle"], "".join(parts), height, vmax, meta["x_label"], uid)


def main() -> None:
    data = json.loads((HERE / "benchmarks.json").read_text())
    for mode, p in PAL.items():
        (HERE / f"chart-moe-{mode}.svg").write_text(moe_chart(p, data["moe"]["rows"], data["moe"]))
        for key, uid in (("short", "sc"), ("long", "lc")):
            spec = data[key]
            (HERE / f"chart-{key}-{mode}.svg").write_text(single_chart(p, spec["rows"], spec, uid))
    print("wrote", sorted(q.name for q in HERE.glob("chart-*.svg")))


if __name__ == "__main__":
    main()
