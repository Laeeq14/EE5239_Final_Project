"""Aggregate sweep results into CSV tables and report figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from constrained_ft.analysis.plots import generate_lm_plots
from constrained_ft.analysis.sensitivity import (
    compute_finite_diff_sensitivity,
    compute_h1_efficiency_comparison,
    compute_h2_oscillation_stats,
    load_sweep_summaries,
    summaries_to_dataframe,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze constrained fine-tuning sweep outputs.")
    parser.add_argument("--sweep-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.sweep_dir) / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = load_sweep_summaries(args.sweep_dir)
    if not summaries:
        raise FileNotFoundError(f"No run_summary.json files found under {args.sweep_dir}")

    df = summaries_to_dataframe(summaries)
    df.to_csv(out_dir / "runs.csv", index=False)

    sens_df = compute_finite_diff_sensitivity(df, method_label="aug_lag")
    if not sens_df.empty:
        sens_df.to_csv(out_dir / "sensitivity_h3.csv", index=False)

    osc_df = compute_h2_oscillation_stats(summaries)
    if not osc_df.empty:
        osc_df.to_csv(out_dir / "oscillation_h2.csv", index=False)

    h1 = compute_h1_efficiency_comparison(df)
    if h1:
        (out_dir / "efficiency_h1.json").write_text(json.dumps(h1, indent=2))

    figs = generate_lm_plots(summaries, out_dir)
    print(f"Saved {len(summaries)} run summaries and {len(figs)} figures to {out_dir}")


if __name__ == "__main__":
    main()
