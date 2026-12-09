from pathlib import Path
import numpy as np
import slangpy as spy
import device as spy_device
from hw4 import record
import window
from hw2 import hw2_scene

from final_proj_character.character_animation import HeadTiltAnimation
from final_proj_character.character_model import make_character_scene
from final_proj_character.character_render import CharacterRenderer

SLANG_PATH = str(Path(__file__).resolve().parent / "fire.slang")


def _init_embers(count=256, seed=42):
    rng = np.random.default_rng(seed)
    positions = np.zeros((count, 3), dtype=np.float32)
    velocities = np.zeros((count, 3), dtype=np.float32)
    lifetimes = np.zeros(count, dtype=np.float32)
    max_lifetimes = rng.uniform(0.8, 2.2, size=count).astype(np.float32)
    sizes = rng.uniform(0.015, 0.045, size=count).astype(np.float32)

    for i in range(count):
        positions[i] = [
            rng.uniform(-1.6, 1.6),
            rng.uniform(-0.85, -0.15),
            rng.uniform(-1.4, -0.25),
        ]
        velocities[i] = [
            rng.uniform(-0.15, 0.15),
            rng.uniform(0.45, 1.25),
            rng.uniform(-0.15, 0.15),
        ]
        lifetimes[i] = rng.uniform(0.0, max_lifetimes[i])

    return positions, velocities, lifetimes, max_lifetimes, sizes


def proj_fire(args):
    width = args.width
    height = args.height
    duration = max(args.duration, 1e-3)
    fps = max(args.fps, 1)
    dt = 1.0 / fps

    gpu_device = spy.create_device()

    # Offscreen fire + ember texture
    fire_img = gpu_device.create_texture(
        format=spy.Format.rgba32_float,
        width=width,
        height=height,
        usage=spy.TextureUsage.shader_resource
        | spy.TextureUsage.unordered_access
        | spy.TextureUsage.copy_source,
    )

    ember_count = 256
    pos_np, vel_np, life_np, max_life_np, size_np = _init_embers(ember_count)

    pos_buf = gpu_device.create_buffer(
        element_count=ember_count,
        struct_size=12,
        usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
        data=pos_np,
    )
    vel_buf = gpu_device.create_buffer(
        element_count=ember_count,
        struct_size=12,
        usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
        data=vel_np,
    )
    life_buf = gpu_device.create_buffer(
        element_count=ember_count,
        struct_size=4,
        usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
        data=life_np,
    )
    max_life_buf = gpu_device.create_buffer(
        element_count=ember_count,
        struct_size=4,
        usage=spy.BufferUsage.shader_resource,
        data=max_life_np,
    )
    size_buf = gpu_device.create_buffer(
        element_count=ember_count,
        struct_size=4,
        usage=spy.BufferUsage.shader_resource,
        data=size_np,
    )
    spawn_pos_buf = gpu_device.create_buffer(
        element_count=ember_count,
        struct_size=12,
        usage=spy.BufferUsage.shader_resource,
        data=pos_np.copy(),
    )
    spawn_vel_buf = gpu_device.create_buffer(
        element_count=ember_count,
        struct_size=12,
        usage=spy.BufferUsage.shader_resource,
        data=vel_np.copy(),
    )

    update_embers_shader = spy_device.load_compute_shader(
        gpu_device, SLANG_PATH, "update_embers"
    )
    render_fire_shader = spy_device.load_compute_shader(
        gpu_device, SLANG_PATH, "render_fire_scene"
    )

    # Low-angle camera looking upward at the character and fire behind him (HW2 lookat)
    cam_pos = [0.0, -0.55, 1.45]
    cam_target = [0.0, 0.28, -0.10]
    fov_x = 58.0

    static_cam_transforms = [
        {
            "lookat": {
                "position": cam_pos,
                "target": cam_target,
                "up": [0.0, 1.0, 0.0],
            }
        }
    ]
    static_cam_to_world = spy.float4x4(
        np.ascontiguousarray(
            hw2_scene.compose_transformations(static_cam_transforms),
            dtype=np.float32,
        )
    )

    char_root_transform = [
        {"scale": [0.55, 0.55, 0.55]},
        {"translate": [0.0, -0.88, 0.22]},
    ]
    char_root_matrix = hw2_scene.compose_transformations(char_root_transform)
    char_scene = make_character_scene(
        root_transform=char_root_transform,
        resolution=(width, height),
        camera_position=cam_pos,
        camera_target=cam_target,
        s=0.46,
        light_dir=(0.25, 0.55, 0.78),
        light_color=(0.52, 0.44, 0.40),
    )
    char_renderer = CharacterRenderer(
        gpu_device,
        char_scene,
        outline=True,
        outline_px=2.0,
        band_levels=(0.24, 0.52, 0.82),
    )
    head_anim = HeadTiltAnimation(char_scene.meshes, char_root_matrix)

    # Hide placeholder AABB once real character is rendered
    placeholder_center = spy.float3(0.0, -10.0, 0.0)
    placeholder_half_extents = spy.float3(0.01, 0.01, 0.01)

    state = {
        "t": float(args.time),
        "paused": False,
    }

    def _copy_full_texture(command_encoder, dst, src):
        extent = spy.uint3(src.width, src.height, 1)
        zero = spy.uint3(0, 0, 0)
        command_encoder.copy_texture(dst, 0, 0, zero, src, 0, 0, zero, extent)

    def step_and_render(command_encoder):
        t = state["t"]
        raw_t = min(max(t / 4.0, 0.0), 1.0)
        build_t = raw_t * raw_t * (3.0 - 2.0 * raw_t)
        flicker = 1.0 + 0.12 * np.sin(t * 9.0) + 0.06 * np.cos(t * 17.3)
        step_dt = dt if not state["paused"] else 0.0

        # 1. Symplectic Euler ember update (HW4.1)
        update_embers_shader.kernel.dispatch(
            thread_count=[ember_count, 1, 1],
            command_encoder=command_encoder,
            positions=pos_buf,
            velocities=vel_buf,
            lifetimes=life_buf,
            max_lifetimes=max_life_buf,
            spawn_positions=spawn_pos_buf,
            spawn_velocities=spawn_vel_buf,
            ember_count=ember_count,
            dt=step_dt,
            time=t,
        )
        command_encoder.global_barrier()

        # 2. Ray-cast analytic wave fire + embers into fire_img (HW1 + HW3)
        render_fire_shader.kernel.dispatch(
            thread_count=[width, height, 1],
            command_encoder=command_encoder,
            image=fire_img,
            time=t,
            flicker=flicker,
            cam_to_world=static_cam_to_world,
            fov_x=fov_x,
            placeholder_center=placeholder_center,
            placeholder_half_extents=placeholder_half_extents,
            ember_positions=pos_buf,
            ember_lifetimes=life_buf,
            ember_max_lifetimes=max_life_buf,
            ember_sizes=size_buf,
            ember_count=ember_count,
        )
        command_encoder.global_barrier()

        # 3. Copy fire backdrop into character color target and render character (HW2)
        _copy_full_texture(command_encoder, char_renderer.color_image, fire_img)
        command_encoder.global_barrier()

        head_anim.apply(t)
        char_renderer.fire_pos = (0.0, -0.15 + 0.45 * build_t, -0.85)
        char_renderer.fire_color = (1.0, 0.36, 0.04)
        char_renderer.fire_intensity = (0.55 + 1.55 * build_t) * flicker
        char_renderer.render(command_encoder, clear_color=False)

        if not state["paused"]:
            state["t"] += dt

    class _FireAppAdapter:
        def __init__(self, device, color_image, step_fn):
            self.device = device
            self.color_image = color_image
            self._step_fn = step_fn

        def draw(self, command_encoder):
            self._step_fn(command_encoder)

        def run(self):
            viewer = window.App(self.device, self.color_image)

            def on_keyboard_event(event):
                if event.key == spy.KeyCode.space and event.is_key_press():
                    state["paused"] = not state["paused"]

            viewer.window.on_keyboard_event = on_keyboard_event

            def render(command_encoder, vars, target_img):
                self._step_fn(command_encoder)

            viewer.run({}, render)

    app = _FireAppAdapter(gpu_device, char_renderer.color_image, step_and_render)
    if args.output:
        record.record_hw4(
            app,
            step_and_render,
            args.output,
            duration=duration,
            fps=fps,
            dt=dt,
        )
    else:
        app.run()