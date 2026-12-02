"""
Render the README benchmark charts (light + dark SVG) from benchmarks.json.

    python docs/assets/make_charts.py

Numbers come only from docs/assets/benchmarks.json, which mirrors the tables in
docs/BENCHMARKS.md (medians of logged runs). The README shows each chart with
<picture> so GitHub picks the variant matching the reader's theme; the tables
next to the charts are the accessible table view.
"""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

HERE = Path(__file__).parent

# Reference data-viz palette: categorical slots 1-2 (validated adjacent pair,
# both modes), text inks and recessive grid per mode.
THEMES = {
    "light": dict(bg="#ffffff", border="#d0d7de", text="#191919", muted="#666666", grid="#e3e3e3", axis="#bdbdbd",
                  s1="#257de0", s2="#f47230"),
    "dark": dict(bg="#0d1117", border="#30363d", text="#efefef", muted="#9c9c9c", grid="#30363d", axis="#545d68",
                 s1="#338ced", s2="#e76624"),
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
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


def _bar(x0, y, w, h, color, tip):
    """Horizontal bar anchored at x0, rounded only at the data end."""
    r = min(RADIUS, w / 2, h / 2)
    x1 = x0 + w
    d = (f"M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} "
         f"V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z")
    return f'<path d="{d}" fill="{color}"><title>{escape(tip)}</title></path>'


def _frame(t, title, subtitle, body, height, scale_max, x_label):
    plot_w = W - LABEL_W - RIGHT_PAD
    grid = []
    for v in _ticks(scale_max):
        if v > scale_max * 1.001:
            break
        x = LABEL_W + plot_w * v / scale_max
        grid.append(f'<line x1="{x:.1f}" y1="76" x2="{x:.1f}" y2="{height - 44}" '
                    f'stroke="{t["grid"]}" stroke-width="1"/>')
        lab = "0" if v == 0 else f"{v / 1000:,.0f}k"
        grid.append(f'<text x="{x:.1f}" y="{height - 28}" fill="{t["muted"]}" font-size="11" '
                    f'text-anchor="middle">{lab}</text>')
    grid.append(f'<text x="{LABEL_W + plot_w / 2:.1f}" y="{height - 12}" fill="{t["muted"]}" '
                f'font-size="11" text-anchor="middle">{escape(x_label)}</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" '
            f'viewBox="0 0 {W} {height}" font-family="{FONT}" role="img" '
            f'aria-label="{escape(title)}">'
            f'<title>{escape(title)}</title>'
            # Solid card: readable even when GitHub shows the variant that does not
            # match the page theme (<picture> follows the OS setting, not GitHub's).
            f'<rect x="0.5" y="0.5" width="{W - 1}" height="{height - 1}" rx="10" '
            f'fill="{t["bg"]}" stroke="{t["border"]}"/>'
            f'<text x="18" y="28" fill="{t["text"]}" font-size="16" font-weight="600">{escape(title)}</text>'
            f'<text x="18" y="48" fill="{t["muted"]}" font-size="12">{escape(subtitle)}</text>'
            + "".join(grid) + body + "</svg>")


def moe_chart(t, rows, meta):
    vmax = max(max(r["native"], r["grouped"]) for r in rows) * 1.05
    plot_w = W - LABEL_W - RIGHT_PAD
    y = 94
    parts = []
    # legend (two series): swatch + text-token label
    lx = LABEL_W
    for color, name in ((t["s1"], meta["grouped_label"]), (t["s2"], meta["native_label"])):
        parts.append(f'<rect x="{lx}" y="62" width="10" height="10" rx="2" fill="{color}"/>'
                     f'<text x="{lx + 15}" y="71" fill="{t["text"]}" font-size="12">{escape(name)}</text>')
        lx += 34 + int(7.2 * len(name))
    for r in rows:
        parts.append(f'<text x="{LABEL_W - 12}" y="{y + BAR_H + 4}" fill="{t["text"]}" '
                     f'font-size="12.5" text-anchor="end">{escape(r["label"])}</text>')
        parts.append(f'<text x="{LABEL_W - 12}" y="{y + BAR_H + 19}" fill="{t["muted"]}" '
                     f'font-size="11" text-anchor="end">{escape(r["setup"])}</text>')
        for i, (key, color) in enumerate((("grouped", t["s1"]), ("native", t["s2"]))):
            v = r[key]
            w = plot_w * v / vmax
            yy = y + i * (BAR_H + GAP)
            tip = f'{r["label"]} · {r["setup"]} · {meta[key + "_label"]}: {_fmt(v)} tok/s'
            parts.append(_bar(LABEL_W, yy, w, BAR_H, color, tip))
            txt = f"{_fmt(v)}"
            if key == "grouped":
                txt += f'  ·  {r["grouped"] / r["native"]:.1f}× faster'
            weight = "600" if key == "grouped" else "400"
            parts.append(f'<text x="{LABEL_W + w + 6:.1f}" y="{yy + BAR_H - 4}" fill="{t["text"]}" '
                         f'font-size="11.5" font-weight="{weight}">{escape(txt)}</text>')
        y += 2 * BAR_H + GAP + GROUP_GAP
    height = y + 44
    return _frame(t, meta["title"], meta["subtitle"], "".join(parts), height, vmax, meta["x_label"])


def single_chart(t, rows, meta):
    vmax = max(r["value"] for r in rows) * 1.05
    plot_w = W - LABEL_W - RIGHT_PAD
    y = 76
    parts = []
    for r in rows:
        w = plot_w * r["value"] / vmax
        parts.append(f'<text x="{LABEL_W - 12}" y="{y + BAR_H - 3}" fill="{t["text"]}" '
                     f'font-size="12.5" text-anchor="end">{escape(r["label"])}</text>')
        tip = f'{r["label"]}: {_fmt(r["value"])} tok/s' + (f' · {r["note"]}' if r.get("note") else "")
        parts.append(_bar(LABEL_W, y, w, BAR_H + 2, t["s1"], tip))
        txt = _fmt(r["value"]) + (f'  ·  {r["note"]}' if r.get("note") else "")
        parts.append(f'<text x="{LABEL_W + w + 6:.1f}" y="{y + BAR_H - 3}" fill="{t["text"]}" '
                     f'font-size="11.5">{escape(txt)}</text>')
        y += BAR_H + 2 + 10
    height = y + 50
    return _frame(t, meta["title"], meta["subtitle"], "".join(parts), height, vmax, meta["x_label"])


def main() -> None:
    data = json.loads((HERE / "benchmarks.json").read_text())
    for mode, t in THEMES.items():
        (HERE / f"chart-moe-{mode}.svg").write_text(moe_chart(t, data["moe"]["rows"], data["moe"]))
        for key in ("short", "long"):
            spec = data[key]
            (HERE / f"chart-{key}-{mode}.svg").write_text(single_chart(t, spec["rows"], spec))
    print("wrote", sorted(p.name for p in HERE.glob("chart-*.svg")))


if __name__ == "__main__":
    main()
