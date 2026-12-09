import numpy as np
from hw2 import hw2_scene


def make_uv_sphere(stacks=32, slices=64):
    if stacks < 2 or slices < 3:
        raise ValueError("make_uv_sphere needs stacks >= 2 and slices >= 3")
    i = np.arange(stacks + 1, dtype=np.float64)
    j = np.arange(slices + 1, dtype=np.float64)
    theta = np.pi * i / stacks
    phi = 2.0 * np.pi * j / slices
    theta, phi = np.meshgrid(theta, phi, indexing='ij')
    sin_t = np.sin(theta)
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
            a = r * row + c
            b = a + 1
            d = a + row
            e = d + 1
            if r != 0:
                faces.append((a, d, b))
            if r != stacks - 1:
                faces.append((b, d, e))
    vertices = positions.astype(np.float32)
    normals = vertices.copy()
    return (vertices,
            np.asarray(faces, dtype=np.int32),
            normals,
            uvs.astype(np.float32))


def ellipsoid_transform(radii, rotation=(0.0, 0.0, 0.0), center=(0.0, 0.0, 0.0)):
    return [
        {'scale': [float(r) for r in radii]},
        {'rotate_x': [float(rotation[0])]},
        {'rotate_y': [float(rotation[1])]},
        {'rotate_z': [float(rotation[2])]},
        {'translate': [float(c) for c in center]},
    ]


def make_ellipsoid_mesh(transform, material, sphere=None,
                        stacks=32, slices=64):
    if sphere is None:
        sphere = make_uv_sphere(stacks, slices)
    vertices, faces, normals, uvs = sphere
    material = {
        'Kd': [0.5, 0.5, 0.5],
        'Ks': [0.5, 0.5, 0.5],
        'exponent': 32.0,
        **material,
    }
    vertex_colors = np.tile(np.asarray(material['Kd'], dtype=np.float32),
                            (len(vertices), 1))
    return hw2_scene.TriangleMesh(
        vertices, faces, vertex_colors, normals, uvs,
        model_matrix=hw2_scene.compose_transformations(transform),
        transform_keyframes=[],
        material=material)
