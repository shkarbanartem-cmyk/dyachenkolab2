from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import zipfile

import numpy as np


@dataclass
class Mesh:
    name: str
    vertices: np.ndarray
    faces: list[list[int]]

    @property
    def triangles(self) -> np.ndarray:
        """Return all faces triangulated as an (M, 3) array of vertex indices."""
        triangles: list[list[int]] = []
        for face in self.faces:
            if len(face) < 3:
                continue
            if len(face) == 3:
                triangles.append(face)
                continue
            # Fan triangulation: (0, i, i + 1). OBJ faces in this dataset are simple polygons.
            for i in range(1, len(face) - 1):
                triangles.append([face[0], face[i], face[i + 1]])
        if not triangles:
            return np.empty((0, 3), dtype=np.int64)
        return np.asarray(triangles, dtype=np.int64)


def extract_zip(zip_path: str | Path, out_dir: str | Path) -> list[Path]:
    zip_path = Path(zip_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(out_dir)
    return sorted(out_dir.glob("*.obj"))


def parse_obj(path: str | Path) -> Mesh:
    """Parse vertices and polygonal faces from a Wavefront OBJ file.

    The parser intentionally supports only the subset needed for this lab:
    `v` records and `f` records. Texture/normal indices in faces are ignored.
    """
    path = Path(path)
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    object_name = path.stem
    with path.open("r", encoding="utf-8", errors="ignore") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "o" and len(parts) > 1:
                object_name = parts[1]
            elif parts[0] == "v" and len(parts) >= 4:
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "f" and len(parts) >= 4:
                indices: list[int] = []
                for item in parts[1:]:
                    vertex_index = item.split("/")[0]
                    # OBJ is 1-indexed. Negative indices are relative to the current vertex list.
                    index = int(vertex_index)
                    if index < 0:
                        index = len(vertices) + index
                    else:
                        index -= 1
                    indices.append(index)
                faces.append(indices)
    return Mesh(name=object_name, vertices=np.asarray(vertices, dtype=np.float64), faces=faces)


def write_obj(path: str | Path, mesh: Mesh, header: str | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.write("# surface reconstruction lab output\n")
        if header:
            for line in header.splitlines():
                file.write(f"# {line}\n")
        file.write(f"o {mesh.name}\n")
        for vertex in mesh.vertices:
            file.write(f"v {vertex[0]:.8f} {vertex[1]:.8f} {vertex[2]:.8f}\n")
        for face in mesh.faces:
            face_indices = " ".join(str(int(index) + 1) for index in face)
            file.write(f"f {face_indices}\n")


def write_xyz(path: str | Path, points: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, points, fmt="%.8f")


def read_xyz(path: str | Path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.float64)


def discover_dataset(zip_path: str | Path, extract_dir: str | Path, include_combined_scene: bool) -> list[Path]:
    obj_paths = extract_zip(zip_path, extract_dir)
    if not include_combined_scene:
        obj_paths = [path for path in obj_paths if path.name != "19.obj"]
    return obj_paths
