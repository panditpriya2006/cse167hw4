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
