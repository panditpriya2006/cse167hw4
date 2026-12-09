# Cel-Shaded Cartoon Character Implementation

**Geometry.** I built the character in a separate 'final_proj_character/' package on top of our HW2.7 pipeline. 'make_uv_sphere()' builds one indexed unit sphere (32×64 by default) with smooth normals and UVs. It skips the triangles that would collapse to zero area at the poles and winds every triangle counter-clockwise as seen from outside. All 16 parts (torso, head, eyes, pupils, nose, mouth, arms, hands, legs and feet) reuse that sphere with their own scale -> rotate -> translate model matrix. Left-side parts are mirrored across x = 0 to make the right side. Working with non-uniformly scaled ellipsoids showed me why normals have to be transformed by the inverse transpose of the model matrix.

**Toon shading and outlines.** My fragment shader replaces smooth Phong shading with three flat light levels (0.38, 0.70, 1.0) that switch at n·l = 0.05 and 0.5. Band edges are softened to about a pixel with `fwidth` and `smoothstep`, and specular highlights are a hard on/off cutoff. The outlines use the inverted-hull technique. A first pass pushes each vertex outward along its world-space normal and draws only back faces (front-face culling) in black. Then the shaded pass draws on top with back faces culled. Scaling the push by 'clip.w' keeps the outline about 3 px wide no matter how far away the character is. Debugging an all-NaN render also taught me to keep my own Python references to the GPU texture views, once I did, the render worked.

**Pose and animation.** 'raised_arm()' places each arm along a line from the shoulder tilted outward from vertical and gives the hand the same rotation, so the two stay connected. For the idle animation, the head, eyes, pupils, nose and mouth rotate together ±4 degrees on a 4-second sine wave around a neck pivot at (0, 1.2, 0). Each frame only updates those seven model matrices, so the body never moves. This made it click for me how translate–rotate–translate back turns a group of parts into one rigid unit.

**Testing.** I checked my work with temporary Python scripts written during development but they aren't saved in the repository.

- **Mesh:** array shapes, index ranges, normals, UVs, no zero-area triangles, outward winding.
- **Renders:** front, three-quarter, side and back views, with no NaN or infinite pixels in any of them.
- **Visibility:** I gave each part a unique flat colour and counted its pixels to confirm all 16 parts were visible from the front and at 35 degrees.
- **Image diffs:** when I added the animation, static renders (no animation time given) stayed pixel-identical to the renders from before.
- **Animation and pose:** the facial features stayed locked to the head through the tilt, the body didn't move, and in a sampled check the raised arms and hands never touched the head.

## Figures

![Figure 1: Front view of the character](report_images/figure1.png)

*Figure 1. Front view of the cel-shaded character with black inverted-hull outlines and the raised-arm pose.*

![Figure 2: Three-quarter view with outlines](report_images/figure2.png)

![Figure 2: Three-quarter view without outlines](report_images/figure2_no_outline.png)

*Figure 2. Three-quarter view (turned 35°), comparing the character with and without outlines.*

![Figure 3: Head tilt at t = 1 second](report_images/figure3_t1.png)

![Figure 3: Head tilt at t = 3 seconds](report_images/figure3_t3.png)

*Figure 3. Head tilt at t = 1 s and t = 3 s, showing the head and facial features rotating while the body stays still.*

---

## Animated Fire, Particle Embers, and Scene Integration Implementation

**Animated fire shader.** Building directly on top of the cel-shaded character pipeline and our HW1–HW4 framework, I implemented the background environment, animated flames, ember particles, and scene compositing in a standalone `final_proj/` package driven by a `proj_fire` subcommand in `main.py`. In `fire.slang`, a `[numthreads(8, 8, 1)]` compute kernel generates primary camera rays per pixel (patterned after `hw3_4.slang`) from the shared `cam_to_world` matrix (composed via `hw2_scene.compose_transformations`) and horizontal field of view (`fov_x`) using `xform_pt` and `xform_vec` from `hw3_common.slang`. Rays intersect a vertical fire plane behind the character ($z = -0.85$). To produce rising, undulating flames without pre-rendered sprites or video, the shader evaluates an analytic superposition of time-scrolled `sin` and `cos` waves (`flame_wave_field`) shaped by a Gaussian central arch and side lobes. A `smoothstep` buildup envelope (`build_t`) transitions the fire from a low bed of flames into a towering central blaze over 4 seconds, while a multi-stop `lerp` and `smoothstep` color ramp (`fire_ramp`) maps heat values across ember brown, deep orange, bright amber, and hot gold and composites over the pitch-black backdrop using `alpha_blend` from `hw1_7.slang`.

**Ember particle system.** Extending the symplectic Euler particle integration pattern from `hw4_1.slang`, `update_embers` runs in a `[numthreads(64, 1, 1)]` compute kernel to update structured buffers of 256 particle positions, velocities, and lifetimes over `dt`. Active particles accelerate upward under constant buoyancy (`vel += buoyancy * dt; pos += vel * dt;`) with sinusoidal horizontal sway, and reset deterministically to pre-initialized spawn buffers (`spawn_positions`, `spawn_velocities`) once their lifetime expires. During `render_fire_scene`, each active ember projects onto the camera ray (`dot(ep, rd)`) and adds an exponential radial glow attenuated by age-based `smoothstep` fade-in/fade-out and the fire's flicker factor.

**Dynamic fire lighting, camera framing, and compositing.** To match the low-angle bust framing of the reference meme and make the character appear lit by the flames rather than pasted over a background, both passes share the same `time`, upward-angled `cam_to_world` matrix (`cam_pos = [0, -0.55, 1.45]` looking up toward `cam_target = [0, 0.28, -0.10]`), and oscillating `flicker` intensity. Each frame, the compute shader writes the fire and ember background into an offscreen `rgba32_float` texture (`fire_img`), which is copied into `char_renderer.color_image` via `copy_texture` before executing `CharacterRenderer.render()` with `clear_color=False` (`LoadOp.load` on color and `LoadOp.clear` on depth). Simultaneously, the host updates `HeadTiltAnimation` and passes `fire_pos`, `fire_color`, and `fire_intensity` into `character_toon.slang`, extending our HW2.7 diffuse and specular lighting math with distance attenuation, cel-quantized back-bounce lighting, a warm rim highlight along silhouette edges, and specular glints on glossy facial features as the fire grows.

**Testing.** I verified the fire environment and character integration across standalone and combined runs before exporting the final animated clips via `hw4.record.record_hw4`:

- **Shader and buffer integrity:** Confirmed all compute kernels (`update_embers`, `render_fire_scene`) and render pipelines compiled cleanly without NaN/Inf pixel outputs or texture subresource layer errors during `copy_texture`.
- **Standalone environment isolation:** Tested the analytic wave flames, ember symplectic Euler integration/respawning, and flicker curve independently against an analytic AABB placeholder volume (`intersect_aabb_range` from `hw3_common.slang`) before merging with the character pass.
- **Camera and depth alignment:** Verified that `cam_to_world` and projection parameters aligned between the ray-cast fire plane and the rasterized character across eye-level, down-angled, and low-angle close-up framing adjustments so the character occluded the flames cleanly.
- **Lighting and temporal consistency:** Inspected animated clips across the buildup timeline (t = 0 s to t = 6 s) to confirm that the fire surge, ember drift, head-tilt animation, and warm rim/bounce illumination on the character stayed synchronized.

### Animated Scene Clips

![Figure 4: Early ember buildup animation](report_images/figure4_fire_early.png)

*Figure 4. Early animated clip (t = 0.0–0.5 s) showing rising ember particles drifting upward in the dark backdrop alongside the initial low flame bed and warm rim lighting on the cel-shaded character.*

![Figure 5: Rising central inferno and dynamic firelight reflection](report_images/figure5_fire_peak.png)

*Figure 5. Full animated clip (t = 0.0–4.0 s) showing the analytic wave flames rising and surging toward the center, drifting embers, and intensified orange-gold bounce and rim highlights across the character.*