from pathlib import Path
import numpy as np
import slangpy as spy
import device as spy_device
import window
from hw2 import hw2_scene

SLANG_PATH = str(Path(__file__).resolve().parent / "fire.slang")


def _to_uint8_rgb(frame_rgba):
    arr = np.asarray(frame_rgba)
    rgb = np.clip(arr[..., :3], 0.0, 1.0) if arr.dtype.kind == "f" else arr[..., :3]
    if arr.dtype.kind == "f":
        rgb = (rgb * 255.0).astype(np.uint8)
    else:
        rgb = rgb.astype(np.uint8)
    return np.ascontiguousarray(rgb)


def _save_video(frames, output_path, fps):
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb_frames = [_to_uint8_rgb(f) for f in frames]

    try:
        import imageio.v3 as iio
        iio.imwrite(out_path, np.stack(rgb_frames, axis=0), fps=fps)
        return
    except Exception:
        pass

    try:
        import imageio
        writer = imageio.get_writer(str(out_path), fps=fps)
        for frame in rgb_frames:
            writer.append_data(frame)
        writer.close()
        return
    except Exception:
        pass

    try:
        import cv2
        h, w, _ = rgb_frames[0].shape
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
        for frame in rgb_frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        return
    except Exception:
        pass

    frames_dir = out_path.parent / f"{out_path.stem}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for idx, frame in enumerate(rgb_frames):
        spy.imageio.imwrite(str(frames_dir / f"frame_{idx:04d}.png"), frame)
    print(f"No video encoder package found; saved PNG frames to {frames_dir}")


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
            rng.uniform(-0.85, 0.2),
            rng.uniform(-1.4, -0.2),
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
    total_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / fps

    gpu_device = spy.create_device()
    img = gpu_device.create_texture(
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

    update_embers_shader = spy_device.load_compute_shader(
        gpu_device, SLANG_PATH, "update_embers"
    )
    render_fire_shader = spy_device.load_compute_shader(
        gpu_device, SLANG_PATH, "render_fire_scene"
    )

    # Fixed camera built with hw2_scene.compose_transformations (no camera motion)
    static_cam_transforms = [
        {
            "lookat": {
                "position": [0.0, 0.15, 2.6],
                "target": [0.0, -0.15, -0.3],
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

    fov_x = 60.0
    placeholder_center = spy.float3(0.0, -0.35, 0.2)
    placeholder_half_extents = spy.float3(0.28, 0.55, 0.25)

    state = {
        "t": float(args.time),
        "paused": False,
        "frames": [],
    }

    def step_and_render(command_encoder):
        t = state["t"]
        flicker = 1.0 + 0.12 * np.sin(t * 9.0) + 0.06 * np.cos(t * 17.3)
        step_dt = dt if not state["paused"] else 0.0

        update_embers_shader.kernel.dispatch(
            thread_count=[ember_count, 1, 1],
            command_encoder=command_encoder,
            positions=pos_buf,
            velocities=vel_buf,
            lifetimes=life_buf,
            max_lifetimes=max_life_buf,
            ember_count=ember_count,
            dt=step_dt,
            time=t,
        )
        command_encoder.global_barrier()

        render_fire_shader.kernel.dispatch(
            thread_count=[width, height, 1],
            command_encoder=command_encoder,
            image=img,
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

        if not state["paused"]:
            state["t"] += dt

    if args.output:
        for _ in range(total_frames):
            cmd = gpu_device.create_command_encoder()
            step_and_render(cmd)
            gpu_device.submit_command_buffer(cmd.finish())
            gpu_device.wait_for_idle()
            state["frames"].append(img.to_numpy())

        if args.output.endswith(".mp4"):
            _save_video(state["frames"], args.output, fps)
        elif args.output.endswith(".npy"):
            np.save(args.output, np.stack(state["frames"], axis=0))
        else:
            spy.imageio.imwrite(args.output, _to_uint8_rgb(state["frames"][-1]))
        return

    viewer = window.App(gpu_device, img)

    def on_keyboard_event(event):
        if event.key == spy.KeyCode.space and event.is_key_press():
            state["paused"] = not state["paused"]

    viewer.window.on_keyboard_event = on_keyboard_event

    def render(command_encoder, vars, target_img):
        step_and_render(command_encoder)

    viewer.run({}, render)