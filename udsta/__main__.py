"""Command line entry point for the CPU reference implementation."""

import argparse
import tempfile
from pathlib import Path

from .data import PROFILES, prepare, read_pool
from .protocol import MODELS
from .report import compare, report, verify


def main():
    p = argparse.ArgumentParser(prog="python -m udsta")
    commands = p.add_subparsers(dest="cmd", required=True)
    commands.add_parser(
        "smoke", help="train and reload both policies in a temporary directory"
    )
    by = commands.add_parser(
        "prepare", help="build local geographic pools from two licensed CSVs"
    )
    for k in ("spots", "orders", "out"):
        by.add_argument("--" + k, type=Path, required=True)
    tr = commands.add_parser("train")
    ev = commands.add_parser("evaluate")
    check = commands.add_parser("verify")
    for sub in (tr, ev, check):
        sub.add_argument("--pool", type=Path)
    for sub in (tr, ev):
        sub.add_argument("--profile", choices=PROFILES, default="syn_urban")
        sub.add_argument("--out", type=Path, required=True)
    tr.add_argument("--method", choices=MODELS, required=True)
    tr.add_argument("--init", type=int, default=2022)
    tr.add_argument("--episodes", type=int, default=None)
    tr.add_argument(
        "--variant", choices=["both", "coverage", "utility"], default="both"
    )
    ev.add_argument(
        "--models",
        type=Path,
        nargs="+",
        help="training output directories (default: bundled)",
    )
    ev.add_argument(
        "--grid", action="store_true", help="all 10 unique line-plot settings"
    )
    ev.add_argument(
        "--extensions",
        action="store_true",
        help="include the linear and cost-reranked controls on syn12/syn14",
    )
    check.add_argument("folder", type=Path)
    check.add_argument(
        "--reference",
        action="store_true",
        help="also compare scores with the bundled table",
    )
    check.add_argument(
        "--axes",
        action="store_true",
        help="weight all 12 plotted points (requires --grid output)",
    )
    args = p.parse_args()
    if args.cmd == "prepare":
        return prepare(args.spots, args.orders, args.out)
    if args.cmd == "verify":
        pool = read_pool(args.pool) if args.pool else None
        verify(args.folder, pool)
        if args.reference:
            compare(args.folder)
        report(args.folder / "scores.csv", args.axes)
        return

    from .experiment import evaluate, train

    if args.cmd != "smoke" and args.profile.startswith("geo") and not args.pool:
        p.error("geographic data require --pool")
    if (
        args.cmd == "evaluate"
        and args.extensions
        and args.profile not in ("syn12", "syn14")
    ):
        p.error("--extensions requires syn12 or syn14")
    if args.cmd == "smoke":
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / m for m in MODELS]
            for m, f in zip(MODELS, paths):
                train(f, "syn_urban", m, 2022, episodes=2, workers=1)
            evaluate(root / "eval", "syn_urban", paths, seeds=(91001,))
            verify(root / "eval")
            report(root / "eval" / "scores.csv")
        return
    pool = read_pool(args.pool) if args.pool else None
    if args.cmd == "train":
        train(
            args.out,
            args.profile,
            args.method,
            args.init,
            args.episodes,
            args.variant,
            pool,
        )
    elif args.cmd == "evaluate":
        evaluate(args.out, args.profile, args.models, pool, args.grid, args.extensions)
        report(args.out / "scores.csv")


if __name__ == "__main__":
    main()
