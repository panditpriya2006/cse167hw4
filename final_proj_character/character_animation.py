import math

import numpy as np

HEAD_ASSEMBLY = ('head', 'eye_left', 'eye_right', 'pupil_left', 'pupil_right',
                 'nose', 'mouth')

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
        return self.amplitude * math.sin(2.0 * math.pi * t / self.period)

    def apply(self, t):
        A = self.root @ _rotate_z_about(self.pivot, self.angle(t)) @ self.root_inv
        for mesh, rest in self.targets:
            mesh.model_matrix = (A @ rest).astype(np.float32)

    def reset(self):
        for mesh, rest in self.targets:
            mesh.model_matrix = rest.astype(np.float32)
