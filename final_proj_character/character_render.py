"""
Stand-alone and compositable cel-shaded renderer for the procedural character.

Built on the HW2.7 conventions (slangpy render pipeline, StructuredBuffer
vertex pulling, uint32 index buffers, d32 depth test, the same clip
projection and output handling) with two passes:

  1. outline pass: inverted hull, front faces culled, solid outline color
  2. toon pass:    original meshes, back faces culled, quantized lighting +
                   dynamic firelight reflection (back-bounce, rim, highlight)

Usage (from the repository root):

  uv run python -m final_proj_character.character_render -output outputs/character.png
  uv run python -m final_proj_character.character_render -turn 35 -output outputs/character_3q.png
  uv run python -m final_proj_character.character_render -time 1 -output outputs/character_tilt.png
  uv run python -m final_proj_character.character_render            # interactive window (head tilt)
"""
import argparse
import math
from pathlib import Path

import numpy as np
import slangpy as spy

import buffer
import image
import window
from hw2 import hw2_scene

from .character_animation import HeadTiltAnimation
from .character_model import default_parts, make_character_scene

SHADER_PATH = str(Path(__file__).resolve().parent / "character_toon.slang")

# Cel-shading defaults: three light levels, n.l cut-offs between them.
DEFAULT_BAND_LEVELS = (0.38, 0.70, 1.0)       # shadow, mid, lit
DEFAULT_BAND_THRESHOLDS = (0.05, 0.50)
DEFAULT_HIGHLIGHT_THRESHOLD = 0.8
DEFAULT_OUTLINE_PX = 3.0

# Toon highlight on/off per material (keys of character_model.MATERIALS).
# Fur stays matte: its low Phong exponent made wide pink spots on the red.
DEFAULT_HIGHLIGHT_BY_MATERIAL = {
    'fur': False,
    'eye': True,
    'pupil': True,
    'nose': True,
    'mouth': True,
}

# Part name -> material name, read from the character definition.
PART_MATERIALS = {part.name: part.material for part in default_parts()}


def highlight_enabled(part_name, highlight_by_material, highlight_by_part=None):
    """Per-part override first, then the part's material, else enabled."""
    if highlight_by_part and part_name in highlight_by_part:
        return bool(highlight_by_part[part_name])
    material = PART_MATERIALS.get(part_name)
    return bool(highlight_by_material.get(material, True))


def srgb_to_linear(c):
    """Same decode the HW2.7 rgba8_unorm_srgb Kd texture performs on sampling."""
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def world_points(meshes):
    pts = []
    for m in meshes:
        M = np.asarray(m.model_matrix, dtype=np.float64)
        pts.append(m.vertices @ M[:3, :3].T + M[:3, 3])
    return np.concatenate(pts)


def frame_camera(meshes, resolution, yaw=0.0, pitch=8.0, distance=4.5,
                 fill=0.9, z_near=1e-3):
    """
    Return a hw2_scene.Camera that orbits the meshes' bounding-box center
    (yaw/pitch in degrees, yaw 0 = looking from +z) and chooses the HW2
    zoom factor `s` so the whole character spans `fill` of the frame in its
    tighter direction.
    """
    pts = world_points(meshes)
    target = 0.5 * (pts.min(0) + pts.max(0))
    yr, pr = math.radians(yaw), math.radians(pitch)
    position = target + distance * np.array([
        math.sin(yr) * math.cos(pr), math.sin(pr), math.cos(yr) * math.cos(pr)])
    cam_to_world = hw2_scene.compose_transformations([{
        'lookat': {'position': position.tolist(),
                   'target': target.tolist(),
                   'up': [0.0, 1.0, 0.0]}}])

    view = np.linalg.inv(cam_to_world.astype(np.float64))
    p = pts @ view[:3, :3].T + view[:3, 3]
    depth = -p[:, 2]
    if np.any(depth <= z_near):
        raise ValueError("camera is inside the character; increase distance")
    aspect = resolution[0] / resolution[1]
    s = max(np.max(np.abs(p[:, 0]) / depth) / aspect,
            np.max(np.abs(p[:, 1]) / depth)) / fill
    return hw2_scene.Camera(cam_to_world, [], tuple(resolution), float(s), z_near)


class CharacterRenderer:
    def __init__(self, device, scene, outline=True,
                 outline_px=DEFAULT_OUTLINE_PX, outline_color=(0.0, 0.0, 0.0),
                 band_levels=DEFAULT_BAND_LEVELS,
                 band_thresholds=DEFAULT_BAND_THRESHOLDS,
                 highlight_threshold=DEFAULT_HIGHLIGHT_THRESHOLD,
                 highlight_by_material=None, highlight_by_part=None,
                 fire_pos=(0.0, 0.25, -0.85),
                 fire_color=(1.0, 0.42, 0.06),
                 fire_intensity=0.0):
        """
        highlight_by_material -- {material name: bool}; defaults to
                                 DEFAULT_HIGHLIGHT_BY_MATERIAL (fur matte)
        highlight_by_part     -- optional {part name: bool} overrides,
                                 e.g. {'nose': False}
        fire_pos              -- world-space position of the fire light source
        fire_color            -- linear RGB color of the fire reflection
        fire_intensity        -- scalar multiplier (0.0 disables fire bounce)
        """
        self.device = device
        self.scene = scene
        self.outline = outline
        self.outline_px = outline_px
        self.outline_color = outline_color
        self.band_levels = band_levels
        self.band_thresholds = band_thresholds
        self.highlight_threshold = highlight_threshold
        if highlight_by_material is None:
            highlight_by_material = DEFAULT_HIGHLIGHT_BY_MATERIAL
        self.highlight_by_material = dict(highlight_by_material)
        self.highlight_by_part = dict(highlight_by_part or {})

        # Dynamic fire reflection state (can be updated every frame)
        self.fire_pos = tuple(fire_pos)
        self.fire_color = tuple(fire_color)
        self.fire_intensity = float(fire_intensity)

        width, height = scene.camera.resolution
        self.width, self.height = width, height

        # GPU meshes (HW2.7 layout; UVs are not needed by the toon shader)
        self.gpu_meshes = []
        for mesh in scene.meshes:
            indices_host = np.ascontiguousarray(mesh.faces.reshape(-1), dtype=np.uint32)
            indices = device.create_buffer(size=indices_host.nbytes,
                                           usage=spy.BufferUsage.index_buffer,
                                           data=indices_host)
            self.gpu_meshes.append({
                'vertices': buffer.structured_typed_buffer_from_numpy(
                    device, mesh.vertices, 'float3'),
                'vertex_normals': buffer.structured_typed_buffer_from_numpy(
                    device, mesh.vertex_normals, 'float3'),
                'indices': indices,
                'index_count': int(indices_host.size),
                'Kd': spy.float3(srgb_to_linear(mesh.material['Kd']).tolist()),
                'Ks': spy.float3(
                    [float(x) for x in mesh.material['Ks']]
                    if highlight_enabled(getattr(mesh, 'name', None),
                                         self.highlight_by_material,
                                         self.highlight_by_part)
                    else [0.0, 0.0, 0.0]),
                'exponent': float(mesh.material['exponent']),
                'render_state': spy.RenderState({
                    'viewports': [spy.Viewport.from_size(width, height)],
                    'scissor_rects': [spy.ScissorRect.from_size(width, height)],
                    'index_buffer': spy.BufferOffsetPair(indices),
                    'index_format': spy.IndexFormat.uint32,
                }),
            })

        copy_dst_usage = getattr(spy.TextureUsage, "copy_destination", spy.TextureUsage.copy_dest if hasattr(spy.TextureUsage, "copy_dest") else 0)
        self.color_image = device.create_texture(
            width=width, height=height, format=spy.Format.rgba32_float,
            usage=(spy.TextureUsage.render_target |
                   spy.TextureUsage.shader_resource |
                   spy.TextureUsage.copy_source |
                   copy_dst_usage))
        self.depth_image = device.create_texture(
            width=width, height=height, format=spy.Format.d32_float,
            usage=spy.TextureUsage.depth_stencil)

        def make_pipeline(vertex_entry, fragment_entry, cull_mode):
            program = device.load_program(SHADER_PATH, [vertex_entry, fragment_entry])
            return device.create_render_pipeline(
                program=program,
                input_layout=None,
                primitive_topology=spy.PrimitiveTopology.triangle_list,
                targets=[spy.ColorTargetDesc({"format": self.color_image.format})],
                depth_stencil=spy.DepthStencilDesc({
                    "format": spy.Format.d32_float,
                    "depth_test_enable": True,
                    "depth_write_enable": True,
                    "depth_func": spy.ComparisonFunc.less,
                }),
                rasterizer=spy.RasterizerDesc({
                    "cull_mode": cull_mode,
                    "front_face": spy.FrontFaceMode.counter_clockwise,
                }))

        # The sphere winds counter-clockwise seen from outside.
        self.toon_pipeline = make_pipeline(
            "vertex_main", "fragment_main", spy.CullMode.back)
        self.outline_pipeline = make_pipeline(
            "outline_vertex_main", "outline_fragment_main", spy.CullMode.front)

        # Keep the views referenced: RenderPassDesc does not keep them alive.
        self.color_view = self.color_image.create_view()
        self.depth_view = self.depth_image.create_view()

        bg = scene.background
        self.clear_pass_desc = self._make_pass_desc(bg, spy.LoadOp.clear)
        self.load_pass_desc = self._make_pass_desc(bg, spy.LoadOp.load)

    def _make_pass_desc(self, bg, color_load_op):
        return spy.RenderPassDesc({
            'color_attachments': [spy.RenderPassColorAttachment({
                'view': self.color_view,
                'load_op': color_load_op,
                'store_op': spy.StoreOp.store,
                'clear_value': spy.float4(bg[0], bg[1], bg[2], 1.0),
            })],
            'depth_stencil_attachment': spy.RenderPassDepthStencilAttachment({
                'view': self.depth_view,
                'depth_load_op': spy.LoadOp.clear,
                'depth_store_op': spy.StoreOp.dont_care,
                'depth_clear_value': 1.0,
            }),
        })

    def _projection(self, camera):
        a = self.width / self.height
        return np.array([
            [1 / (camera.s * a), 0, 0, 0],
            [0, 1 / camera.s, 0, 0],
            [0, 0, -1, -camera.z_near],
            [0, 0, -1, 0],
        ], dtype=np.float32)

    def render(self, command_encoder, clear_color=True):
        """
        Render outlines and cel-shaded character meshes.

        Set clear_color=False when compositing over an existing background
        already copied into `self.color_image`.
        """
        camera = self.scene.camera
        cam_to_world = camera.cam_to_world
        view = np.linalg.inv(cam_to_world).astype(np.float32)
        view_projection = self._projection(camera) @ view
        camera_position = spy.float3(cam_to_world[:3, 3].tolist())
        outline_scale = self.outline_px * 2.0 * camera.s / self.height

        draws = []
        for mesh, gpu in zip(self.scene.meshes, self.gpu_meshes):
            model = np.asarray(mesh.model_matrix, dtype=np.float32)
            normal_matrix = np.asarray(np.linalg.inv(model[:3, :3]).T, dtype=np.float32)
            draws.append((gpu, model, normal_matrix))

        pass_desc = self.clear_pass_desc if clear_color else self.load_pass_desc
        render_pass = command_encoder.begin_render_pass(pass_desc)

        # Pass 1: inverted hull (drawn first; the toon pass covers it via depth)
        if self.outline:
            for gpu, model, normal_matrix in draws:
                cursor = spy.ShaderCursor(render_pass.bind_pipeline(self.outline_pipeline))
                cursor.find_field("vertices").write(gpu['vertices'])
                cursor.find_field("vertex_normals").write(gpu['vertex_normals'])
                cursor.find_field("model_matrix").write(spy.float4x4(model))
                cursor.find_field("normal_matrix").write(spy.float3x3(normal_matrix))
                cursor.find_field("view_projection").write(spy.float4x4(view_projection))
                cursor.find_field("outline_scale").write(float(outline_scale))
                cursor.find_field("outline_color").write(spy.float3(list(self.outline_color)))
                self._draw(render_pass, gpu)

        # Pass 2: cel-shaded surfaces + dynamic fire bounce/rim reflection
        for gpu, model, normal_matrix in draws:
            cursor = spy.ShaderCursor(render_pass.bind_pipeline(self.toon_pipeline))
            cursor.find_field("vertices").write(gpu['vertices'])
            cursor.find_field("vertex_normals").write(gpu['vertex_normals'])
            cursor.find_field("MVP").write(spy.float4x4(view_projection @ model))
            cursor.find_field("model_matrix").write(spy.float4x4(model))
            cursor.find_field("normal_matrix").write(spy.float3x3(normal_matrix))
            cursor.find_field("light_dir").write(spy.float3(list(self.scene.light_dir)))
            cursor.find_field("light_color").write(spy.float3(list(self.scene.light_color)))
            cursor.find_field("camera_position").write(camera_position)
            cursor.find_field("fire_pos").write(spy.float3(list(self.fire_pos)))
            cursor.find_field("fire_color").write(spy.float3(list(self.fire_color)))
            cursor.find_field("fire_intensity").write(float(self.fire_intensity))
            cursor.find_field("Kd").write(gpu['Kd'])
            cursor.find_field("Ks").write(gpu['Ks'])
            cursor.find_field("exponent").write(gpu['exponent'])
            cursor.find_field("band_levels").write(spy.float3(list(self.band_levels)))
            cursor.find_field("band_thresholds").write(spy.float2(list(self.band_thresholds)))
            cursor.find_field("highlight_threshold").write(float(self.highlight_threshold))
            self._draw(render_pass, gpu)

        render_pass.end()

    @staticmethod
    def _draw(render_pass, gpu):
        render_pass.set_render_state(gpu['render_state'])
        render_pass.draw_indexed(spy.DrawArguments({
            "vertex_count": gpu['index_count'],
            "instance_count": 1,
            "start_index_location": 0,
        }))

    def render_to_numpy(self):
        command_encoder = self.device.create_command_encoder()
        self.render(command_encoder)
        self.device.submit_command_buffer(command_encoder.finish())
        return self.color_image.to_numpy()


def downsample(img, factor):
    """Box-filter supersampled linear RGBA down by an integer factor."""
    if factor == 1:
        return img
    h, w = img.shape[0] // factor, img.shape[1] // factor
    return img[:h * factor, :w * factor].reshape(h, factor, w, factor, -1).mean(axis=(1, 3))


def build_scene(width=640, height=640, turn=0.0, yaw=0.0, pitch=8.0,
                distance=4.5, fill=0.9):
    """The character scene with turn (character rotate_y, degrees) and an
    auto-framed orbit camera."""
    root = [{'rotate_y': [float(turn)]}] if turn else None
    scene = make_character_scene(root_transform=root, resolution=(width, height))
    # Kept for animations that work in character space.
    scene.root_matrix = hw2_scene.compose_transformations(root or [])
    scene.camera = frame_camera(scene.meshes, (width, height), yaw=yaw,
                                pitch=pitch, distance=distance, fill=fill)
    return scene


def render_character(args):
    ssaa = max(1, int(args.ssaa)) if args.output else 1
    scene = build_scene(args.width * ssaa, args.height * ssaa, turn=args.turn,
                        yaw=args.yaw, pitch=args.pitch, distance=args.distance,
                        fill=args.fill)
    device = spy.create_device()
    renderer = CharacterRenderer(
        device,
        scene,
        outline=not args.no_outline,
        outline_px=args.outline_px * ssaa,
        fire_intensity=args.fire_intensity,
    )
    animation = HeadTiltAnimation(scene.meshes, scene.root_matrix)
    if args.output is None:
        app = window.App(device, renderer.color_image)

        def update(t, vars):
            vars['time'] = t
            return vars

        def render(command_encoder, vars, img):
            if not args.no_animation:
                animation.apply(vars['time'])
            renderer.render(command_encoder)

        app.run({'time': 0.0}, render, update)
    else:
        # PNG output is the rest pose unless a time is requested.
        if args.time is not None and not args.no_animation:
            animation.apply(args.time)
        img = downsample(renderer.render_to_numpy(), ssaa)
        image.save_png(args.output, img)
        print(f"saved {args.output} ({img.shape[1]}x{img.shape[0]}, s={scene.camera.s:.3f})")


def make_arg_parser():
    p = argparse.ArgumentParser(description="Cel-shaded character renderer")
    p.add_argument('-width', type=int, default=640)
    p.add_argument('-height', type=int, default=640)
    p.add_argument('-output', type=str, default=None,
                   help="PNG path; omit to open a window")
    p.add_argument('-turn', type=float, default=0.0,
                   help="rotate the character about y (degrees)")
    p.add_argument('-yaw', type=float, default=0.0, help="orbit the camera (degrees)")
    p.add_argument('-pitch', type=float, default=8.0, help="camera elevation (degrees)")
    p.add_argument('-distance', type=float, default=4.5)
    p.add_argument('-fill', type=float, default=0.9,
                   help="fraction of the frame the character spans")
    p.add_argument('-outline_px', type=float, default=DEFAULT_OUTLINE_PX)
    p.add_argument('--no_outline', action='store_true')
    p.add_argument('-ssaa', type=int, default=2,
                   help="supersampling factor for PNG output")
    p.add_argument('-time', type=float, default=None,
                   help="pose a PNG at this animation time (seconds); "
                        "default is the rest pose")
    p.add_argument('--no_animation', action='store_true',
                   help="keep the rest pose in window mode")
    p.add_argument('-fire_intensity', type=float, default=0.0,
                   help="optional fire rim/bounce intensity for standalone testing")
    return p


if __name__ == "__main__":
    render_character(make_arg_parser().parse_args())