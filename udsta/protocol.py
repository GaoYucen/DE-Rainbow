"""Shared settings and schemas for simulation and independent route checks."""

from pathlib import Path

MODELS = ("dqn", "rainbow")
INIT = (2022, 2023, 2024)
VALIDATION = (31001, 31002, 31003, 31004)
TEST = tuple(range(71001, 71006))
DEFAULT = (60, 1000, 10)
AXES = (
    [(w, 1000, 10) for w in (50, 60, 70, 80)]
    + [(60, n, 10) for n in (800, 900, 1000, 1100)]
    + [(60, 1000, c) for c in (5, 7, 10, 15)]
)
GRID = sorted(set(AXES))
REFERENCE = Path(__file__).resolve().parents[1] / "reference"
FIELDS = [
    "profile",
    "seed",
    "workers",
    "tasks",
    "capacity",
    "method",
    "init",
    "assigned",
    "gross",
    "cost",
    "net",
    "upper",
    "zero_cost",
]
