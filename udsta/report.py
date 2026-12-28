"""Check saved routes and compare paired test means with no default-point inflation."""

import csv
import gzip
import json
import math
from collections import defaultdict
from itertools import zip_longest
from statistics import mean, stdev

from .audit import audit
from .data import draw
from .protocol import AXES, FIELDS, REFERENCE


def expected(meta):
    methods = [("UP", "-"), ("Dis", "-"), ("Pft", "-")]
    if meta["extensions"]:
        methods.append(("linear", "-"))
    for m in meta["models"]:
        name = (
            m["method"] if m["variant"] == "both" else m["method"] + "_" + m["variant"]
        )
        methods.append((name, m["init"]))
        if meta["extensions"]:
            methods.append((name + "_cost", m["init"]))
    for seed in meta["seeds"]:
        for size in meta["sizes"]:
            for name, init in methods:
                yield seed, tuple(size), name, init


def verify(folder, pool=None):
    meta = json.loads((folder / "run.json").read_text())
    count = moves = 0
    previous = None
    with (
        (folder / "scores.csv").open() as f,
        gzip.open(folder / "routes.jsonl.gz", "rt") as g,
    ):
        rows = csv.DictReader(f)
        if rows.fieldnames != FIELDS:
            raise ValueError("unexpected score columns")
        for key, row, line in zip_longest(expected(meta), rows, g):
            if key is None or row is None or line is None:
                raise ValueError("incomplete or extra results")
            seed, size, name, init = key
            if previous != (seed, size):
                d = draw(meta["profile"], seed, *size, pool)
                previous = seed, size
            policy, run, route = json.loads(line)
            if (policy, run) != (name, init):
                raise ValueError("route identifier mismatch")
            totals = audit(d, route)
            fields = [meta["profile"], seed, *size, name, init, totals["assigned"]]
            if [row[k] for k in FIELDS[:8]] != list(map(str, fields)) or int(
                row["zero_cost"]
            ) != int((d["beta"] == 0).sum()):
                raise ValueError("score identifier mismatch")
            for k, v in totals.items():
                if not math.isclose(float(row[k]), v, abs_tol=1e-6, rel_tol=1e-10):
                    raise ValueError(f"wrong {k}")
            count += 1
            moves += len(route)
    if not count:
        raise ValueError("empty evaluation")
    print(count, "routes,", moves, "moves verified")
    return count, moves


def compare(folder):
    """Check every unrounded reference gain component, not just the grand mean."""
    meta = json.loads((folder / "run.json").read_text())
    profile = meta["profile"]
    with (
        (REFERENCE / (profile + ".csv")).open() as f,
        (folder / "scores.csv").open() as g,
    ):
        a, b = csv.DictReader(f), csv.DictReader(g)
        for i, (x, y) in enumerate(zip_longest(a, b), 1):
            if x is None or y is None:
                raise ValueError("reference row count mismatch")
            for k in FIELDS:
                ok = (
                    math.isclose(float(x[k]), float(y[k]), abs_tol=1e-6, rel_tol=1e-10)
                    if k in ("net", "gross", "cost", "upper")
                    else x[k] == y[k]
                )
                if not ok:
                    raise ValueError(
                        f"reference mismatch at row {i} column {k}: {x[k]} vs {y[k]}"
                    )
    print("matched", i, "reference rows")


def summary(file, axis=False):
    cells = defaultdict(dict)
    with file.open() as f:
        for r in csv.DictReader(f):
            size = tuple(int(r[k]) for k in ("workers", "tasks", "capacity"))
            key = (r["method"], r["init"], size)
            if r["seed"] in cells[key]:
                raise ValueError("duplicate result")
            cells[key][r["seed"]] = float(r["net"])
    if axis and set(AXES) != {k[2] for k in cells}:
        raise ValueError("--axes requires all ten grid settings")
    sizes = AXES if axis else sorted({k[2] for k in cells})
    seedsets = {tuple(sorted(x)) for x in cells.values()}
    if len(seedsets) != 1:
        raise ValueError("unpaired seeds")

    def value(method, run, size):
        return mean(cells[method, run, size].values())

    up = [value("UP", "-", s) for s in sizes]
    best = [max(value(k, "-", s) for k in ("UP", "Dis", "Pft")) for s in sizes]
    rows = []
    for method, init in sorted({k[:2] for k in cells}):
        values = [value(method, init, s) for s in sizes]

        def gain(base, values=values):
            if min(base) <= 0:
                return math.nan
            return 100 * mean(v / u - 1 for v, u in zip(values, base))

        rows.append(
            {
                "method": method,
                "init": init,
                "net": mean(values),
                "vs_up": gain(up),
                "vs_best": gain(best),
                "wins": sum(v > b for v, b in zip(values, best)),
            }
        )
    return rows


def report(file, axis=False):
    rows = summary(file, axis)
    print("policy             init     utility      vs UP    vs best   wins")
    for r in rows:
        print(
            "{method:18s} {init:>4s} {net:11.3f} {vs_up:+9.3f}% {vs_best:+9.3f}% {wins:5d}".format(
                **r
            )
        )
    for name in sorted({r["method"] for r in rows}):
        vals = [r["vs_up"] for r in rows if r["method"] == name]
        if len(vals) > 1 and all(map(math.isfinite, vals)):
            print(
                f"{name} vs UP across {len(vals)} training seeds: {mean(vals):+.3f}% (SD {stdev(vals):.3f} pp)"
            )
