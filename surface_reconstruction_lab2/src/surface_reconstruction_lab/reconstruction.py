from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, QhullError, cKDTree

from .io import Mesh


def _unique_points(points: np.ndarray, decimals: int = 8) -> np.ndarray:
    if len(points) == 0:
        return points
    rounded = np.round(points, decimals=decimals)
    _, unique_indices = np.unique(rounded, axis=0, return_index=True)
    return points[np.sort(unique_indices)]


def reconstruct_convex_hull(points: np.ndarray, name: str = "convex_hull") -> Mesh:
    """Fast baseline: boundary of the convex hull.

    This method cannot reproduce holes or concave regions, but it gives a stable
    polygonal surface for almost any 3D point cloud.
    """
    points = _unique_points(points)
    if len(points) < 4:
        return Mesh(name=name, vertices=points, faces=[])
    try:
        hull = ConvexHull(points, qhull_options="QJ")
        faces = [list(map(int, simplex)) for simplex in hull.simplices]
        return Mesh(name=name, vertices=points, faces=faces)
    except QhullError:
        return Mesh(name=name, vertices=points, faces=[])


def _tetra_circumradius(tetra_points: np.ndarray) -> float:
    p0 = tetra_points[0]
    matrix = 2.0 * (tetra_points[1:] - p0)
    rhs = np.sum(tetra_points[1:] ** 2, axis=1) - np.sum(p0 ** 2)
    try:
        center = np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:
        return np.inf
    return float(np.linalg.norm(center - p0))


def _auto_alpha(points: np.ndarray, alpha_factor: float) -> float:
    if len(points) < 2:
        return 0.0
    tree = cKDTree(points)
    distances, _ = tree.query(points, k=min(2, len(points)))
    nn = distances[:, 1] if distances.ndim == 2 else distances
    median_nn = float(np.median(nn[nn > 1e-12])) if np.any(nn > 1e-12) else 0.0
    if median_nn <= 0:
        span = np.linalg.norm(points.max(axis=0) - points.min(axis=0))
        median_nn = span / max(len(points), 1) ** (1.0 / 3.0)
    return alpha_factor * median_nn


def reconstruct_alpha_shape(points: np.ndarray, alpha_factor: float = 3.0, name: str = "alpha_shape") -> Mesh:
    """3D alpha-shape reconstruction through Delaunay tetrahedra filtering.

    Tetrahedra with circumsphere radius below the adaptive threshold are kept.
    Triangles that belong to exactly one kept tetrahedron become output polygons.
    """
    points = _unique_points(points)
    if len(points) < 4:
        return Mesh(name=name, vertices=points, faces=[])
    radius_threshold = _auto_alpha(points, alpha_factor)
    try:
        delaunay = Delaunay(points, qhull_options="QJ")
    except QhullError:
        return reconstruct_convex_hull(points, name=name + "_fallback_hull")

    face_counter: Counter[tuple[int, int, int]] = Counter()
    for simplex in delaunay.simplices:
        tetra_points = points[simplex]
        radius = _tetra_circumradius(tetra_points)
        if radius <= radius_threshold:
            for face in combinations(simplex, 3):
                face_counter[tuple(sorted(int(i) for i in face))] += 1
    faces = [list(face) for face, count in face_counter.items() if count == 1]
    if not faces:
        # Sparse/noisy clouds may produce no filtered tetrahedra. Keep the pipeline usable.
        return reconstruct_convex_hull(points, name=name + "_fallback_hull")
    return Mesh(name=name, vertices=points, faces=faces)


def reconstruct_voxel_surface(points: np.ndarray, grid_size: int = 28, name: str = "voxel_surface") -> Mesh:
    """Voxel boundary reconstruction.

    The point cloud is put into a regular grid. Every occupied voxel contributes
    polygonal quad faces on sides that touch empty space. The result is coarse but
    robust and demonstrates polygon generation without using source mesh faces.
    """
    points = _unique_points(points)
    if len(points) == 0:
        return Mesh(name=name, vertices=points, faces=[])
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    span = maxs - mins
    scale = float(np.max(span))
    if scale <= 1e-12:
        return Mesh(name=name, vertices=points, faces=[])
    margin = 1.5 / grid_size
    normalized = (points - mins) / scale
    normalized = normalized + margin
    grid_span = 1.0 + 2.0 * margin
    coords = np.floor(normalized / grid_span * grid_size).astype(int)
    coords = np.clip(coords, 0, grid_size - 1)
    occupied = {tuple(coord) for coord in coords}

    directions = [
        ((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
        ((-1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
        ((0, 1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
        ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
        ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
        ((0, 0, -1), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]),
    ]
    vertex_map: dict[tuple[int, int, int], int] = {}
    vertices: list[tuple[int, int, int]] = []
    faces: list[list[int]] = []

    for cell in sorted(occupied):
        for normal, corners in directions:
            neighbor = (cell[0] + normal[0], cell[1] + normal[1], cell[2] + normal[2])
            if neighbor in occupied:
                continue
            face_indices: list[int] = []
            for corner in corners:
                key = (cell[0] + corner[0], cell[1] + corner[1], cell[2] + corner[2])
                if key not in vertex_map:
                    vertex_map[key] = len(vertices)
                    vertices.append(key)
                face_indices.append(vertex_map[key])
            faces.append(face_indices)

    vertices_array = np.asarray(vertices, dtype=np.float64)
    vertices_array = vertices_array / grid_size * grid_span
    vertices_array = (vertices_array - margin) * scale + mins
    return Mesh(name=name, vertices=vertices_array, faces=faces)


def reconstruct(points: np.ndarray, method: str, **kwargs) -> Mesh:
    if method == "convex_hull":
        return reconstruct_convex_hull(points, name=method)
    if method == "alpha_shape":
        return reconstruct_alpha_shape(points, alpha_factor=float(kwargs.get("alpha_factor", 3.0)), name=method)
    if method == "voxel_surface":
        return reconstruct_voxel_surface(points, grid_size=int(kwargs.get("grid_size", 28)), name=method)
    raise ValueError(f"Unknown reconstruction method: {method}")
