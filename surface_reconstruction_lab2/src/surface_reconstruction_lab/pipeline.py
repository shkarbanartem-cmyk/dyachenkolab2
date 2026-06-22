from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from .io import discover_dataset, parse_obj, write_obj, write_xyz
from .metrics import Timer, evaluate_reconstruction
from .point_cloud import sample_points_on_mesh
from .reconstruction import reconstruct
from .visualization import plot_faces_vs_error, plot_summary


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def method_params(config: dict, method: str) -> dict:
    params = config.get("reconstruction", {}).get(method, {})
    return params if isinstance(params, dict) else {}


def run_pipeline(config_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = load_config(config_path)
    output_root = Path(config["outputs"]["root"])
    point_dir = output_root / "point_clouds"
    mesh_root = output_root / "reconstructed_meshes"
    metrics_dir = output_root / "metrics"
    figure_dir = output_root / "figures"
    for directory in [point_dir, mesh_root, metrics_dir, figure_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    obj_paths = discover_dataset(
        config["dataset"]["archive"],
        config["dataset"]["extract_dir"],
        include_combined_scene=bool(config["dataset"].get("include_combined_scene", False)),
    )
    pc_cfg = config["point_cloud"]
    metrics_cfg = config["metrics"]
    methods = config["reconstruction"]["methods"]

    rows: list[dict] = []
    for obj_path in obj_paths:
        source = parse_obj(obj_path)
        object_seed = int(pc_cfg["seed"]) + sum(ord(ch) for ch in obj_path.stem)
        points = sample_points_on_mesh(
            source,
            n_points=int(pc_cfg["points_per_object"]),
            seed=object_seed,
            noise_std=float(pc_cfg.get("noise_std", 0.0)),
        )
        write_xyz(point_dir / f"{obj_path.stem}.xyz", points)

        for method in methods:
            params = method_params(config, method)
            with Timer() as timer:
                reconstructed = reconstruct(points, method, **params)
            reconstructed.name = f"{source.name}_{method}"
            out_mesh = mesh_root / method / f"{obj_path.stem}_{method}.obj"
            write_obj(out_mesh, reconstructed, header=f"reconstructed from {obj_path.name} by {method}")
            metric = evaluate_reconstruction(
                source=source,
                points=points,
                reconstructed=reconstructed,
                method=method,
                runtime_sec=timer.elapsed,
                sample_points=int(metrics_cfg["sample_points"]),
                seed=int(metrics_cfg["seed"]),
            )
            rows.append(metric.to_dict())

    metrics = pd.DataFrame(rows)
    summary = (
        metrics.groupby("method", as_index=False)
        .agg(
            mean_chamfer_distance=("chamfer_distance", "mean"),
            mean_hausdorff_distance=("hausdorff_distance", "mean"),
            mean_area_ratio=("area_ratio", "mean"),
            mean_faces=("reconstructed_faces", "mean"),
            mean_runtime_sec=("runtime_sec", "mean"),
        )
        .sort_values("mean_chamfer_distance")
    )
    metrics.to_csv(metrics_dir / "reconstruction_metrics.csv", index=False)
    summary.to_csv(metrics_dir / "summary.csv", index=False)
    plot_summary(summary, figure_dir / "chamfer_by_method.png")
    plot_faces_vs_error(metrics, figure_dir / "faces_vs_error.png")
    return metrics, summary
