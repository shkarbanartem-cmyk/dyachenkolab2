from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .pipeline import run_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lab 2: reconstruct polygon mesh from point clouds.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    os.chdir(repo_root)
    metrics, summary = run_pipeline(args.config)
    print("\nReconstruction summary:")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6g}"))
    print(f"\nSaved {len(metrics)} object-method results to outputs/metrics/reconstruction_metrics.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
