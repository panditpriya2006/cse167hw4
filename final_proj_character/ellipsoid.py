"""
Procedural sphere / ellipsoid meshes in the HW2 TriangleMesh format.

The mesh itself is always an indexed *unit* UV sphere. Ellipsoids are made
by putting a {"scale": [rx, ry, rz]} transform in the mesh's model matrix,
exactly like the HW2 scene JSON files do. The HW2.7 vertex shader already
transforms normals with the inverse transpose of the model matrix, so the
unit-sphere normals stay correct after non-uniform scaling.
"""
import numpy as np
from hw2 import hw2_scene


def make_uv_sphere(stacks=32, slices=64):
    """
    Build an indexed unit UV sphere centered at the origin.

    Returns (vertices [N,3] float32, faces [M,3] int32,
             vertex_normals [N,3] float32, vertex_uvs [N,2] float32).

    Layout: (stacks + 1) rings x (slices + 1) columns. The last column
    duplicates the first one so the UV seam has u = 0 and u = 1, and each
    pole is duplicated per column so every pole triangle gets its own u.
    Phi = 0 points along +z (toward the default camera), y is up, and the
    triangles wind counter-clockwise when seen from outside.
    Triangles that would collapse at the poles are skipped, so every face
    has non-zero area.
    """
    if stacks < 2 or slices < 3:
        raise ValueError("make_uv_sphere needs stacks >= 2 and slices >= 3")

    i = np.arange(stacks + 1, dtype=np.float64)
    j = np.arange(slices + 1, dtype=np.float64)
    theta = np.pi * i / stacks          # 0 at the north pole (+y)
    phi = 2.0 * np.pi * j / slices      # 0 at +z
    theta, phi = np.meshgrid(theta, phi, indexing='ij')

    sin_t = np.sin(theta)
    # Snap the poles exactly so the pole vertices sit at (0, +-1, 0).
    sin_t[0, :] = 0.0
    sin_t[-1, :] = 0.0
    positions = np.stack([
        sin_t * np.sin(phi),
        np.cos(theta),
        sin_t * np.cos(phi),
    ], axis=-1).reshape(-1, 3)
    positions[np.abs(positions) < 1e-12] = 0.0

    uvs = np.stack([
        j[None, :].repeat(stacks + 1, axis=0) / slices,
        i[:, None].repeat(slices + 1, axis=1) / stacks,
    ], axis=-1).reshape(-1, 2)

    row = slices + 1
    faces = []
    for r in range(stacks):
        for c in range(slices):
            a = r * row + c        # upper-left
            b = a + 1              # upper-right
            d = a + row            # lower-left
            e = d + 1              # lower-right
            if r != 0:             # a and b are both the north pole on row 0
                faces.append((a, d, b))
            if r != stacks - 1:    # d and e are both the south pole on the last row
                faces.append((b, d, e))

    vertices = positions.astype(np.float32)
    # On a unit sphere the smooth normal equals the position.
    normals = vertices.copy()
    return (vertices,
            np.asarray(faces, dtype=np.int32),
            normals,
            uvs.astype(np.float32))


def ellipsoid_transform(radii, rotation=(0.0, 0.0, 0.0), center=(0.0, 0.0, 0.0)):
    """
    Transform list in HW2 scene-JSON format: scale -> rotate x/y/z (degrees)
    -> translate. hw2_scene.compose_transformations applies the list in order.
    """
    return [
        {'scale': [float(r) for r in radii]},
        {'rotate_x': [float(rotation[0])]},
        {'rotate_y': [float(rotation[1])]},
        {'rotate_z': [float(rotation[2])]},
        {'translate': [float(c) for c in center]},
    ]


def make_ellipsoid_mesh(transform, material, sphere=None,
                        stacks=32, slices=64):
    """
    Build a hw2_scene.TriangleMesh for one ellipsoid.

    transform -- list of HW2 transform dicts (e.g. from ellipsoid_transform)
    material  -- dict with 'Kd', 'Ks', 'exponent' (same keys and defaults as
                 hw2_scene.parse_scene)
    sphere    -- optional cached result of make_uv_sphere(); pass it in to
                 share one sphere between many parts
    """
    if sphere is None:
        sphere = make_uv_sphere(stacks, slices)
    vertices, faces, normals, uvs = sphere

    material = {
        'Kd': [0.5, 0.5, 0.5],
        'Ks': [0.5, 0.5, 0.5],
        'exponent': 32.0,
        **material,
    }
    # The HW2.7 shader ignores vertex colors, but parse_triangle_mesh always
    # supplies them, so fill them with Kd to keep the data consistent.
    vertex_colors = np.tile(np.asarray(material['Kd'], dtype=np.float32),
                            (len(vertices), 1))

    return hw2_scene.TriangleMesh(
        vertices, faces, vertex_colors, normals, uvs,
        model_matrix=hw2_scene.compose_transformations(transform),
        transform_keyframes=[],
        material=material)
