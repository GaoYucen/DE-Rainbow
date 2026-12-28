"""Verifier regression tests, independent of the simulator."""

import csv
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from statistics import mean

from udsta.protocol import AXES, DEFAULT, FIELDS, GRID, INIT, MODELS, REFERENCE, TEST, VALIDATION
from udsta.report import summary, verify


class Results(unittest.TestCase):
    def test_weights_and_duplicates(self):
        self.assertEqual(AXES.count(DEFAULT), 3)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "scores.csv"
            with p.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(FIELDS)
                for m, n, c in GRID:
                    for name in ("Dis", "Pft", "UP", "dqn"):
                        for seed in (1, 2):
                            value = 10 * seed + (
                                3 if name == "dqn" and (m, n, c) == DEFAULT else 0
                            )
                            w.writerow(
                                [
                                    "syn05",
                                    seed,
                                    m,
                                    n,
                                    c,
                                    name,
                                    "-" if name != "dqn" else "1",
                                    1,
                                    value,
                                    0,
                                    value,
                                    100,
                                    0,
                                ]
                            )
            self.assertAlmostEqual(summary(p)[-1]["vs_up"], 2)
            self.assertAlmostEqual(summary(p, True)[-1]["vs_up"], 5)
            last = p.read_text().splitlines()[-1]
            with p.open("a") as f:
                f.write(last + "\n")
            with self.assertRaises(ValueError):
                summary(p)

    def test_missing_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = {
                "profile": "syn05",
                "seeds": [41001],
                "sizes": [DEFAULT],
                "extensions": False,
                "models": [],
            }
            (root / "run.json").write_text(json.dumps(meta))
            (root / "scores.csv").write_text(",".join(FIELDS) + "\n")
            with gzip.open(root / "routes.jsonl.gz", "wt") as f:
                f.write("")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                verify(root)


class Reference(unittest.TestCase):
    def test_validation_split_and_selection(self):
        self.assertTrue(set(TEST).isdisjoint(VALIDATION))
        self.assertTrue(set(range(2022, 2522)).isdisjoint(set(TEST) | set(VALIDATION)))
        index = json.loads((REFERENCE / "weights.json").read_text())
        self.assertEqual(len(index), 6)
        for policy in MODELS:
            for seed in INIT:
                name = f"syn_urban_{policy}_{seed}.npz"
                self.assertIn(name, index)
                self.assertEqual(index[name]["profile"], "syn_urban")
        for name, meta in index.items():
            self.assertEqual(
                meta["sha256"],
                hashlib.sha256((REFERENCE / "weights" / name).read_bytes()).hexdigest(),
            )

    def test_reference_coverage(self):
        policies = {(m, str(i)) for m in MODELS for i in INIT} | {
            (m, "-") for m in ("Dis", "Pft", "UP")
        }
        for profile in ("syn_urban",):
            with (REFERENCE / f"{profile}.csv").open() as f:
                rows = list(csv.DictReader(f))
            keys = {
                (
                    tuple(int(r[k]) for k in ("workers", "tasks", "capacity")),
                    int(r["seed"]),
                    r["method"],
                    r["init"],
                )
                for r in rows
            }
            self.assertEqual(
                keys, {(s, t, m, i) for s in GRID for t in TEST for m, i in policies}
            )
            self.assertEqual(len(keys), len(rows))
