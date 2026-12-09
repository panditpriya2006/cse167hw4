import math
from dataclasses import dataclass, field, replace

import numpy as np
from hw2 import hw2_scene

from .ellipsoid import ellipsoid_transform, make_ellipsoid_mesh, make_uv_sphere


MATERIALS = {
    'fur':   {'Kd': [0.86, 0.07, 0.06], 'Ks': [0.05, 0.05, 0.05], 'exponent': 8.0},
    'eye':   {'Kd': [0.97, 0.97, 0.95], 'Ks': [0.35, 0.35, 0.35], 'exponent': 64.0},
    'pupil': {'Kd': [0.02, 0.02, 0.02], 'Ks': [0.60, 0.60, 0.60], 'exponent': 96.0},
    'nose':  {'Kd': [1.00, 0.52, 0.05], 'Ks': [0.25, 0.25, 0.25], 'exponent': 32.0},
    'mouth': {'Kd': [0.14, 0.02, 0.03], 'Ks': [0.05, 0.05, 0.05], 'exponent': 8.0},
}


@dataclass
class CharacterPart:
    name: str
    radii: tuple
    center: tuple
    material: str
    rotation: tuple = (0.0, 0.0, 0.0)
    material_overrides: dict = field(default_factory=dict)

    def transform(self):
        return ellipsoid_transform(self.radii, self.rotation, self.center)

    def material_dict(self):
        return {**MATERIALS[self.material], **self.material_overrides}


def mirror_x(part, left_name, right_name):
    cx, cy, cz = part.center
    rx, ry, rz = part.rotation
    left = replace(part, name=left_name)
    right = replace(part, name=right_name,
                    center=(-cx, cy, cz), rotation=(rx, -ry, -rz))
    return left, right


TORSO = CharacterPart('torso', radii=(0.42, 0.50, 0.36), center=(0.0, 0.78, 0.0),
                      material='fur')
HEAD = CharacterPart('head', radii=(0.52, 0.47, 0.45), center=(0.0, 1.55, 0.03),
                     material='fur')
NOSE = CharacterPart('nose', radii=(0.13, 0.11, 0.12), center=(0.0, 1.60, 0.47),
                     material='nose')
MOUTH = CharacterPart('mouth', radii=(0.28, 0.12, 0.06), center=(0.0, 1.38, 0.42),
                      material='mouth')

EYE = CharacterPart('eye', radii=(0.13, 0.17, 0.09), center=(0.15, 1.83, 0.36),
                    material='eye')
PUPIL = CharacterPart('pupil', radii=(0.05, 0.065, 0.03), center=(0.13, 1.81, 0.44),
                      material='pupil')
LEG = CharacterPart('leg', radii=(0.13, 0.28, 0.13), center=(0.19, 0.30, 0.0),
                    material='fur')
FOOT = CharacterPart('foot', radii=(0.15, 0.08, 0.22), center=(0.20, 0.06, 0.08),
                     material='fur')

ARM_SHOULDER = (0.44, 0.95, 0.02)
ARM_RAISE_DEGREES = 48.0
ARM_RADII = (0.11, 0.36, 0.11)
HAND_RADII = (0.13, 0.12, 0.12)
ARM_EMBED = 0.27
HAND_GAP = 0.05


def raised_arm(shoulder=ARM_SHOULDER, raise_degrees=ARM_RAISE_DEGREES,
               arm_radii=ARM_RADII, hand_radii=HAND_RADII,
               embed=ARM_EMBED, hand_gap=HAND_GAP):
    a = math.radians(raise_degrees)
    direction = (math.sin(a), math.cos(a), 0.0)
    rotation = (0.0, 0.0, -raise_degrees)
    def along(distance):
        return tuple(s + distance * d for s, d in zip(shoulder, direction))
    arm = CharacterPart('arm', radii=arm_radii, center=along(embed),
                        rotation=rotation, material='fur')
    hand = CharacterPart('hand', radii=hand_radii,
                         center=along(embed + arm_radii[1] + hand_gap),
                         rotation=rotation, material='fur')
    return arm, hand


ARM, HAND = raised_arm()


def default_parts():
    parts = [TORSO, HEAD]
    for paired, name in [(LEG, 'leg'), (FOOT, 'foot'), (ARM, 'arm'),
                         (HAND, 'hand'), (EYE, 'eye'), (PUPIL, 'pupil')]:
        parts.extend(mirror_x(paired, f'{name}_left', f'{name}_right'))
    parts.extend([NOSE, MOUTH])
    return parts


def build_character(root_transform=None, parts=None, stacks=32, slices=64):
    root_transform = list(root_transform or [])
    parts = default_parts() if parts is None else parts
    sphere = make_uv_sphere(stacks, slices)
    meshes = []
    for part in parts:
        mesh = make_ellipsoid_mesh(part.transform() + root_transform,
                                   part.material_dict(), sphere=sphere)
        mesh.name = part.name
        meshes.append(mesh)
    return meshes


def make_character_scene(root_transform=None,
                         resolution=(640, 640),
                         camera_position=(0.0, 1.2, 4.2),
                         camera_target=(0.0, 1.05, 0.0),
                         s=0.55,
                         background=(0.08, 0.1, 0.14),
                         light_dir=(0.45, 0.65, 0.62),
                         light_color=(1.0, 1.0, 1.0)):
    cam_to_world = hw2_scene.compose_transformations([{
        'lookat': {'position': list(camera_position),
                   'target': list(camera_target),
                   'up': [0.0, 1.0, 0.0]}}])
    camera = hw2_scene.Camera(cam_to_world, [], tuple(resolution), s, 1e-3)
    ld = np.asarray(light_dir, dtype=np.float64)
    ld = tuple((ld / np.linalg.norm(ld)).tolist())
    return hw2_scene.Scene(camera, list(background),
                           build_character(root_transform),
                           1.0, ld, tuple(light_color))
