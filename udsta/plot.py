"""Draw paired relative utilities as SVG using only Python's standard library."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .protocol import AXES, GRID

COLORS = {
    "UP": "#667085",
    "Pft": "#ae620b",
    "Dis": "#7651aa",
    "dqn": "#1467ac",
    "rainbow": "#007962",
}


def render(file):
    cells = defaultdict(dict)
    with file.open() as f:
        for r in csv.DictReader(f):
            if r["method"] not in COLORS:
                continue
            size = tuple(int(r[k]) for k in ("workers", "tasks", "capacity"))
            key = (size, r["method"], r["init"])
            if r["seed"] in cells[key]:
                raise ValueError("duplicate result")
            cells[key][r["seed"]] = float(r["net"])
    if len({tuple(sorted(x)) for x in cells.values()}) != 1:
        raise ValueError("unpaired seeds")
    data = {}
    for size in GRID:
        up = mean(cells[size, "UP", "-"].values())
        for policy in COLORS:
            runs = sorted({k[2] for k in cells if k[1] == policy})
            if not runs or up <= 0:
                raise ValueError("expected all five policies and positive mean UP")
            data[size, policy] = [
                100 * (mean(cells[size, policy, i].values()) / up - 1) for i in runs
            ]
    lo = min(map(min, data.values()))
    hi = max(map(max, data.values()))
    step = max(1, math.ceil((hi - lo) / 6))
    low = math.floor(lo / step) * step
    high = max(step, math.ceil(hi / step) * step)

    def y(v):
        return 326 - 210 * (v - low) / (high - low)

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="404" viewBox="0 0 1080 404" role="img">',
        "<title>Relative net utility by workers, tasks and capacity</title>",
        '<rect width="1080" height="404" fill="#fafbfc"/>',
        '<g font-family="Arial, sans-serif" font-size="14" fill="#23344a">',
    ]

    def label(x, y, text, attr=""):
        lines.append(f'<text x="{x}" y="{y}" {attr}>{text}</text>')

    def line(points, color, width=2, style=""):
        coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        lines.append(
            f'<polyline points="{coords}" stroke="{color}" stroke-width="{width}" fill="none" {style}/>'
        )

    label(26, 35, "Net utility relative to UP", 'font-size="21" font-weight="bold"')
    for i, (name, color) in enumerate(COLORS.items()):
        x = 491 + i * 105
        line([(x, 30), (x + 23, 30)], color, 3)
        label(x + 29, 35, {"dqn": "DQN", "rainbow": "Rainbow"}.get(name, name))
    for col, title in enumerate(("Workers", "Tasks", "Capacity per worker")):
        left = 67 + col * 354
        label(left, 83, title, 'font-weight="bold" font-size="17"')
        settings = AXES[4 * col : 4 * col + 4]
        xs = [left + i * 88 for i in range(4)]
        for v in range(low, high + 1, step):
            label(left - 10, y(v) + 5, f"{v}%", 'text-anchor="end" fill="#536177"')
            line([(left, y(v)), (left + 264, y(v))], "#dfe6ec", 1)
        for x, s in zip(xs, settings):
            label(x, 350, str(s[col]), 'text-anchor="middle"')
        for method, color in COLORS.items():
            series = [data[s, method] for s in settings]
            if len(series[0]) > 1:
                boundary = [(x, y(min(v))) for x, v in zip(xs, series)] + [
                    (x, y(max(v))) for x, v in reversed(list(zip(xs, series)))
                ]
                coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in boundary)
                lines.append(
                    f'<polygon points="{coords}" fill="{color}" opacity=".12"/>'
                )
            pts = [(x, y(mean(v))) for x, v in zip(xs, series)]
            line(
                pts,
                color,
                2.5,
                'stroke-dasharray="6 4"' if method in ("Pft", "Dis") else "",
            )
            for x, h in pts:
                lines.append(f'<circle cx="{x}" cy="{h:.1f}" r="3.3" fill="{color}"/>')
    label(
        26,
        386,
        "Each point compares test means at one setting. Shading spans the training seeds when multiple fits are available.",
        'fill="#536177"',
    )
    return "\n".join(lines + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    svg = render(args.scores)
    with args.output.open("x") as f:
        f.write(svg)
