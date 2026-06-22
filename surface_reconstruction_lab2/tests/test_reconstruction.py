import numpy as np

from surface_reconstruction_lab.reconstruction import reconstruct_alpha_shape, reconstruct_convex_hull, reconstruct_voxel_surface


def cube_points():
    return np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
            [0.5, 0, 0.5], [1, 0.5, 0.5], [0.5, 1, 0.5], [0, 0.5, 0.5],
        ],
        dtype=float,
    )


def test_convex_hull_returns_polygons():
    mesh = reconstruct_convex_hull(cube_points())
    assert len(mesh.vertices) >= 8
    assert len(mesh.faces) > 0
    assert all(len(face) == 3 for face in mesh.faces)


def test_alpha_shape_returns_polygons_or_fallback():
    mesh = reconstruct_alpha_shape(cube_points(), alpha_factor=4.0)
    assert len(mesh.vertices) >= 8
    assert len(mesh.faces) > 0


def test_voxel_surface_returns_quad_polygons():
    mesh = reconstruct_voxel_surface(cube_points(), grid_size=8)
    assert len(mesh.vertices) > 0
    assert len(mesh.faces) > 0
    assert all(len(face) == 4 for face in mesh.faces)
