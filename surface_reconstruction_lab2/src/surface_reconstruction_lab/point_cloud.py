from __future__ import annotations

import numpy as np

from .io import Mesh


def triangle_areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    if len(triangles) == 0:
        return np.empty(0, dtype=np.float64)
    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def sample_points_on_mesh(mesh: Mesh, n_points: int, seed: int = 42, noise_std: float = 0.0) -> np.ndarray:
    """Uniformly sample points on mesh triangles.

    Original vertices are included first when possible. This makes the produced cloud
    deterministic and preserves important sharp details from the source OBJ.
    """
    rng = np.random.default_rng(seed)
    triangles = mesh.triangles
    if len(mesh.vertices) == 0:
        return np.empty((0, 3), dtype=np.float64)
    if len(triangles) == 0:
        points = mesh.vertices.copy()
    else:
        areas = triangle_areas(mesh.vertices, triangles)
        positive = areas > 1e-12
        triangles = triangles[positive]
        areas = areas[positive]
        if len(triangles) == 0:
            points = mesh.vertices.copy()
        else:
            n_sampled = max(0, n_points - min(len(mesh.vertices), n_points // 3))
            probs = areas / areas.sum()
            chosen = rng.choice(len(triangles), size=n_sampled, replace=True, p=probs)
            tri = triangles[chosen]
            a = mesh.vertices[tri[:, 0]]
            b = mesh.vertices[tri[:, 1]]
            c = mesh.vertices[tri[:, 2]]
            r1 = rng.random(n_sampled)
            r2 = rng.random(n_sampled)
            sqrt_r1 = np.sqrt(r1)
            sampled = (1.0 - sqrt_r1)[:, None] * a + (sqrt_r1 * (1.0 - r2))[:, None] * b + (sqrt_r1 * r2)[:, None] * c
            keep_vertices = mesh.vertices[: min(len(mesh.vertices), n_points - len(sampled))]
            points = np.vstack([keep_vertices, sampled]) if len(keep_vertices) else sampled
    if len(points) > n_points:
        indices = rng.choice(len(points), size=n_points, replace=False)
        points = points[indices]
    elif len(points) < n_points and len(points) > 0:
        extra = rng.choice(len(points), size=n_points - len(points), replace=True)
        points = np.vstack([points, points[extra]])
    if noise_std > 0:
        points = points + rng.normal(scale=noise_std, size=points.shape)
    return points.astype(np.float64)
