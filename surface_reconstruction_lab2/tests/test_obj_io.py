from pathlib import Path

import numpy as np

from surface_reconstruction_lab.io import Mesh, parse_obj, write_obj


def test_obj_roundtrip(tmp_path: Path):
    mesh = Mesh(
        name="triangle",
        vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        faces=[[0, 1, 2]],
    )
    path = tmp_path / "triangle.obj"
    write_obj(path, mesh)
    loaded = parse_obj(path)
    assert loaded.name == "triangle"
    assert loaded.vertices.shape == (3, 3)
    assert loaded.faces == [[0, 1, 2]]


def test_quad_is_triangulated():
    mesh = Mesh(
        name="quad",
        vertices=np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float),
        faces=[[0, 1, 2, 3]],
    )
    assert mesh.triangles.tolist() == [[0, 1, 2], [0, 2, 3]]
