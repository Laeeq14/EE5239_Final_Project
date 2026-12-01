"""Run the convex sanity study on L2-regularized logistic regression."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from constrained_ft.convex.study import run_convex_study


def main() -> None:
    parser = argparse.ArgumentParser(description="Run convex logistic regression sanity study.")
    parser.add_argument("--out-dir", type=str, default="outputs/convex_study")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = run_convex_study(out_dir=args.out_dir, seed=args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
