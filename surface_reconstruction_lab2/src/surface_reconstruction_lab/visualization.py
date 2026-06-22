from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_summary(summary: pd.DataFrame, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = summary.sort_values("mean_chamfer_distance")
    plt.figure(figsize=(9, 5))
    plt.bar(data["method"], data["mean_chamfer_distance"])
    plt.ylabel("Mean Chamfer distance")
    plt.xlabel("Reconstruction method")
    plt.title("Point cloud to polygon mesh reconstruction quality")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_faces_vs_error(metrics: pd.DataFrame, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    for method, group in metrics.groupby("method"):
        plt.scatter(group["reconstructed_faces"], group["chamfer_distance"], label=method)
    plt.xlabel("Number of reconstructed polygons")
    plt.ylabel("Chamfer distance")
    plt.title("Model complexity vs reconstruction error")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
