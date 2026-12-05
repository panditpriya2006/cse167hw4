"""
Idle head-tilt animation for the procedural character.

The head assembly (head, eyes, pupils, nose, mouth) rolls side to side about
the character's forward (z) axis around a neck pivot, following a sine wave.
Only the meshes' model matrices change each frame; vertex buffers, materials
and the rest of the body are untouched.

Per-frame matrix for a head-assembly part:

    M(t) = Root * T(pivot) * Rz(angle(t)) * T(-pivot) * Root^-1 * M_rest

where M_rest = Root * Part is the rest-pose model matrix that
build_character() produced, so the tilt happens in character space and
still works when the whole character has been turned with a root transform.
"""
import math

import numpy as np

HEAD_ASSEMBLY = ('head', 'eye_left', 'eye_right', 'pupil_left', 'pupil_right',
                 'nose', 'mouth')

# Between the top of the torso (y = 1.28) and the bottom of the head
# (y = 1.08), on the body's center line.
NECK_PIVOT = (0.0, 1.20, 0.0)
TILT_DEGREES = 4.0
PERIOD_SECONDS = 4.0


def _rotate_z_about(pivot, degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    R = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    T = np.eye(4); T[:3, 3] = pivot
    T_inv = np.eye(4); T_inv[:3, 3] = -np.asarray(pivot, dtype=np.float64)
    return T @ R @ T_inv


class HeadTiltAnimation:
    def __init__(self, meshes, root_matrix=None, parts=HEAD_ASSEMBLY,
                 pivot=NECK_PIVOT, amplitude_degrees=TILT_DEGREES,
                 period_seconds=PERIOD_SECONDS):
        """
        meshes      -- the scene's TriangleMesh list (each with a `name`)
        root_matrix -- 4x4 root transform the character was built with
                       (identity if none)
        """
        self.root = np.eye(4) if root_matrix is None else np.asarray(root_matrix, np.float64)
        self.root_inv = np.linalg.inv(self.root)
        self.pivot = pivot
        self.amplitude = amplitude_degrees
        self.period = period_seconds
        self.targets = [(m, np.asarray(m.model_matrix, np.float64).copy())
                        for m in meshes if getattr(m, 'name', None) in parts]
        missing = set(parts) - {m.name for m, _ in self.targets}
        if missing:
            raise ValueError(f"head-assembly parts not found: {sorted(missing)}")

    def angle(self, t):
        """Tilt in degrees at time t (seconds); 0 at t = 0."""
        return self.amplitude * math.sin(2.0 * math.pi * t / self.period)

    def apply(self, t):
        """Set the head-assembly model matrices for time t."""
        A = self.root @ _rotate_z_about(self.pivot, self.angle(t)) @ self.root_inv
        for mesh, rest in self.targets:
            mesh.model_matrix = (A @ rest).astype(np.float32)

    def reset(self):
        """Restore the rest pose."""
        for mesh, rest in self.targets:
            mesh.model_matrix = rest.astype(np.float32)
