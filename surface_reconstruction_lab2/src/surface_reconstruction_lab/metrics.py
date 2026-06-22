from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import numpy as np
from scipy.spatial import cKDTree

from .io import Mesh
from .point_cloud import sample_points_on_mesh, triangle_areas


@dataclass
class MeshMetrics:
    object_name: str
    method: str
    source_vertices: int
    source_faces: int
    point_count: int
    reconstructed_vertices: int
    reconstructed_faces: int
    source_area: float
    reconstructed_area: float
    area_ratio: float
    chamfer_distance: float
    hausdorff_distance: float
    runtime_sec: float

    def to_dict(self) -> dict:
        return asdict(self)


def mesh_surface_area(mesh: Mesh) -> float:
    triangles = mesh.triangles
    if len(triangles) == 0:
        return 0.0
    return float(triangle_areas(mesh.vertices, triangles).sum())


def _sample_mesh_or_vertices(mesh: Mesh, n_points: int, seed: int) -> np.ndarray:
    if len(mesh.triangles) == 0:
        return mesh.vertices
    return sample_points_on_mesh(mesh, n_points=n_points, seed=seed)


def chamfer_and_hausdorff(reference: Mesh, reconstructed: Mesh, n_points: int = 2048, seed: int = 123) -> tuple[float, float]:
    if len(reference.vertices) == 0 or len(reconstructed.vertices) == 0:
        return float("inf"), float("inf")
    ref_points = _sample_mesh_or_vertices(reference, n_points=n_points, seed=seed)
    rec_points = _sample_mesh_or_vertices(reconstructed, n_points=n_points, seed=seed + 1)
    if len(ref_points) == 0 or len(rec_points) == 0:
        return float("inf"), float("inf")
    ref_tree = cKDTree(ref_points)
    rec_tree = cKDTree(rec_points)
    dist_rec_to_ref, _ = ref_tree.query(rec_points, k=1)
    dist_ref_to_rec, _ = rec_tree.query(ref_points, k=1)
    chamfer = float(np.mean(dist_rec_to_ref ** 2) + np.mean(dist_ref_to_rec ** 2))
    hausdorff = float(max(np.max(dist_rec_to_ref), np.max(dist_ref_to_rec)))
    return chamfer, hausdorff


def evaluate_reconstruction(
    source: Mesh,
    points: np.ndarray,
    reconstructed: Mesh,
    method: str,
    runtime_sec: float,
    sample_points: int,
    seed: int,
) -> MeshMetrics:
    source_area = mesh_surface_area(source)
    reconstructed_area = mesh_surface_area(reconstructed)
    area_ratio = reconstructed_area / source_area if source_area > 1e-12 else float("nan")
    chamfer, hausdorff = chamfer_and_hausdorff(source, reconstructed, n_points=sample_points, seed=seed)
    return MeshMetrics(
        object_name=source.name,
        method=method,
        source_vertices=len(source.vertices),
        source_faces=len(source.faces),
        point_count=len(points),
        reconstructed_vertices=len(reconstructed.vertices),
        reconstructed_faces=len(reconstructed.faces),
        source_area=source_area,
        reconstructed_area=reconstructed_area,
        area_ratio=area_ratio,
        chamfer_distance=chamfer,
        hausdorff_distance=hausdorff,
        runtime_sec=runtime_sec,
    )


class Timer:
    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.elapsed = time.perf_counter() - self.start
