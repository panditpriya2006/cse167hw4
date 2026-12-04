static const float EPSILON = 1e-3;
static const float EPS = 1e-4;

// --- Reused / adapted from hw3_common.slang ---
float3 xform_pt(float4x4 xform, float3 pt) {
    return mul(xform, float4(pt, 1.0)).xyz;
}

float3 xform_vec(float4x4 xform, float3 vec) {
    return mul(xform, float4(vec, 0.0)).xyz;
}

bool intersect_aabb_range(
    float3 p_min,
    float3 p_max,
    float3 ray_org,
    float3 ray_dir,
    float t_min,
    inout float t_max)
{
    for (int i = 0; i < 3; i++) {
        float inv_dir = 1.0 / ray_dir[i];
        float t0 = (p_min[i] - ray_org[i]) * inv_dir;
        float t1 = (p_max[i] - ray_org[i]) * inv_dir;
        if (inv_dir < 0.0) {
            float tmp = t1;
            t1 = t0;
            t0 = tmp;
        }
        t_min = max(t0, t_min);
        t_max = min(t1, t_max);
        if (t_max < t_min) {
            return false;
        }
    }
    return true;
}

// --- Reused from hw1_7.slang ---
float3 alpha_blend(float3 behind, float4 foreground) {
    return foreground.rgb * foreground.a + behind * (1.0 - foreground.a);
}

// --- Procedural noise & flame color gradient for fire ---
float hash11(float n) {
    return frac(sin(n) * 43758.5453123);
}

float hash21(float2 p) {
    p = frac(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return frac(p.x * p.y);
}

float noise2D(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);

    float a = hash21(i);
    float b = hash21(i + float2(1.0, 0.0));
    float c = hash21(i + float2(0.0, 1.0));
    float d = hash21(i + float2(1.0, 1.0));

    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float fbm2D(float2 p) {
    float val = 0.0;
    float amp = 0.5;
    float2x2 rot = float2x2(0.8, -0.6, 0.6, 0.8);
    for (int i = 0; i < 5; i++) {
        val += amp * noise2D(p);
        p = mul(rot, p * 2.03) + float2(13.7, 7.1);
        amp *= 0.5;
    }
    return val;
}

float3 fire_ramp(float heat) {
    heat = saturate(heat);
    float3 dark_red = float3(0.55, 0.03, 0.0);
    float3 orange   = float3(1.0, 0.32, 0.02);
    float3 yellow   = float3(1.0, 0.82, 0.15);
    float3 hot_core = float3(1.0, 0.98, 0.72);

    float3 col = lerp(dark_red, orange, smoothstep(0.08, 0.45, heat));
    col = lerp(col, yellow, smoothstep(0.45, 0.78, heat));
    col = lerp(col, hot_core, smoothstep(0.78, 1.0, heat));
    return col;
}

void respawn_ember(uint id, float time, out float3 pos, out float3 vel, out float life) {
    float r1 = hash11(float(id) * 1.13 + floor(time * 7.0));
    float r2 = hash11(float(id) * 2.71 + 19.3);
    float r3 = hash11(float(id) * 4.19 + 31.7);

    pos = float3(
        lerp(-1.55, 1.55, r1),
        lerp(-0.88, -0.15, r2 * 0.6),
        lerp(-1.5, -0.25, r3)
    );
    vel = float3(
        lerp(-0.22, 0.22, hash11(float(id) * 5.3 + r1)),
        lerp(0.55, 1.35, r2),
        lerp(-0.15, 0.15, r3)
    );
    life = 0.0;
}

// --- Per-particle update patterned after hw4_1.slang / hw4_2.slang ---
[shader("compute")]
[numthreads(64, 1, 1)]
void update_embers(
    uint tid : SV_DispatchThreadID,
    RWStructuredBuffer<float3> positions,
    RWStructuredBuffer<float3> velocities,
    RWStructuredBuffer<float> lifetimes,
    StructuredBuffer<float> max_lifetimes,
    uniform uint ember_count,
    uniform float dt,
    uniform float time)
{
    if (tid >= ember_count) {
        return;
    }

    float3 pos = positions[tid];
    float3 vel = velocities[tid];
    float life = lifetimes[tid] + dt;
    float max_life = max_lifetimes[tid];

    if (life >= max_life) {
        respawn_ember(tid, time, pos, vel, life);
    } else {
        float swirl = sin(time * 3.5 + pos.y * 5.0 + float(tid)) * 0.35;
        vel.x = lerp(vel.x, swirl, saturate(dt * 2.0));
        vel.y += 0.25 * dt;
        pos += vel * dt;
    }

    positions[tid] = pos;
    velocities[tid] = vel;
    lifetimes[tid] = life;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void render_fire_scene(
    uint2 tid : SV_DispatchThreadID,
    RWTexture2D<float4> image,
    uniform float time,
    uniform float flicker,
    uniform float4x4 cam_to_world,
    uniform float fov_x,
    uniform float3 placeholder_center,
    uniform float3 placeholder_half_extents,
    StructuredBuffer<float3> ember_positions,
    StructuredBuffer<float> ember_lifetimes,
    StructuredBuffer<float> ember_max_lifetimes,
    StructuredBuffer<float> ember_sizes,
    uniform uint ember_count)
{
    uint width, height;
    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    // Camera ray generation patterned after hw3_4.slang using cam_to_world + fov_x
    float aspect = float(width) / float(height);
    float fov_x_rad = radians(fov_x);
    float plane_w = 2.0 * tan(fov_x_rad * 0.5);
    float plane_h = plane_w / aspect;

    float u = (float(tid.x) + 0.5) / float(width);
    float v = (float(tid.y) + 0.5) / float(height);

    float xp = plane_w * (u - 0.5);
    float yp = plane_h * (0.5 - v);

    float3 ro = xform_pt(cam_to_world, float3(0.0, 0.0, 0.0));
    float3 rd = normalize(xform_vec(cam_to_world, float3(xp, yp, -1.0)));

    float3 bg = lerp(float3(0.03, 0.02, 0.02), float3(0.10, 0.03, 0.015), saturate((1.0 - v) * 0.7));
    float3 color = bg;
    float closest_t = 1e9;

    // Ground plane at y = -0.9 with distance-attenuated fire light (hw2_7 / hw3_2 style)
    if (rd.y < -EPS) {
        float t_plane = (-0.9 - ro.y) / rd.y;
        if (t_plane > EPSILON && t_plane < closest_t) {
            closest_t = t_plane;
            float3 hit_p = ro + rd * t_plane;
            float3 light_pos = float3(0.0, 0.1, -0.75);
            float3 to_light = light_pos - hit_p;
            float dist_light = max(length(to_light), EPS);
            float3 l_dir = to_light / dist_light;
            float3 n = float3(0.0, 1.0, 0.0);

            float3 Kd = float3(0.08, 0.07, 0.07);
            float3 ambient = 0.2 * Kd;
            float n_dot_l = max(0.0, dot(n, l_dir));
            float3 light_intensity = float3(1.0, 0.42, 0.06) * flicker / (1.0 + 0.45 * dist_light * dist_light);
            float3 diffuse = Kd * light_intensity * n_dot_l;
            color = ambient + diffuse;
        }
    }

    // Placeholder foreground volume using intersect_aabb_range
    float3 pmin = placeholder_center - placeholder_half_extents;
    float3 pmax = placeholder_center + placeholder_half_extents;
    float t_hit_max = closest_t;
    if (intersect_aabb_range(pmin, pmax, ro, rd, EPSILON, t_hit_max)) {
        closest_t = t_hit_max;
        float3 hit_p = ro + rd * closest_t;
        float3 c = (hit_p - placeholder_center) / max(placeholder_half_extents, float3(EPS));
        float3 abs_c = abs(c);
        float3 n = float3(0.0, 0.0, 1.0);
        if (abs_c.x > abs_c.y && abs_c.x > abs_c.z) n = float3(sign(c.x), 0.0, 0.0);
        else if (abs_c.y > abs_c.z) n = float3(0.0, sign(c.y), 0.0);
        else n = float3(0.0, 0.0, sign(c.z));

        float3 fire_pos = float3(0.0, 0.15, -0.8);
        float3 l_dir = normalize(fire_pos - hit_p);
        float3 view_dir = normalize(ro - hit_p);
        float rim = pow(saturate(1.0 - max(dot(n, view_dir), 0.0)), 2.5);
        float back_glow = saturate(dot(-n, l_dir) * 0.5 + 0.5);
        float3 base_col = float3(0.35, 0.35, 0.40);
        color = 0.2 * base_col + base_col * (0.75 * flicker * back_glow) + float3(1.0, 0.45, 0.08) * rim * 0.65 * flicker;
    }

    // Procedural fire: starts low & flat across width, then rises and builds toward the center
    float fire_z = -0.85;
    if (abs(rd.z) > EPS) {
        float t_fire = (fire_z - ro.z) / rd.z;
        if (t_fire > EPSILON && t_fire < closest_t) {
            float3 fp = ro + rd * t_fire;
            float base_y = -0.9;

            // Animate buildup from 0.0 (flat & low) -> 1.0 (risen & peaked in center)
            float raw_t = saturate(time / 4.0);
            float build_t = raw_t * raw_t * (3.0 - 2.0 * raw_t); // smoothstep ease-in-out

            // Center peak profile: 1.0 at x = 0, tapering toward the sides
            float center_weight = exp(-(fp.x * fp.x) / 0.55);
            float side_taper = lerp(1.0, 0.25 + 0.75 * center_weight, build_t);

            // Flame height rises over time, with extra height surging in the middle
            float base_height = lerp(0.55, 1.05, build_t);
            float center_surge = lerp(0.0, 1.55, build_t) * center_weight;
            float local_max_h = base_height + center_surge;

            float h_norm = (fp.y - base_y) / max(local_max_h, EPS);

            if (h_norm >= -0.05 && h_norm <= 1.2) {
                float2 fuv = float2(fp.x * 2.2, max(h_norm, 0.0) * 2.4);
                float2 scroll_uv = float2(fuv.x, fuv.y - time * 1.55);
                float n1 = fbm2D(scroll_uv * 2.2 + float2(0.0, time * 0.35));
                float n2 = fbm2D(scroll_uv * 4.5 - float2(time * 0.55, time * 1.9));

                float width_mask = 1.0 - smoothstep(1.3, 2.3, abs(fp.x));
                float top_falloff = 1.0 - smoothstep(0.25, 0.98, h_norm - 0.32 * (n1 - 0.5));
                float heat = top_falloff
                           * (0.55 * n1 + 0.55 * n2)
                           * side_taper
                           * width_mask
                           * lerp(1.2, 1.65, build_t * center_weight)
                           * flicker;

                if (heat > 0.04) {
                    float3 fcol = fire_ramp(heat);
                    float alpha = saturate(heat * 1.35);
                    color = alpha_blend(color, float4(fcol, alpha));
                }
            }
        }
    }

    // Embers & sparks
    for (uint i = 0; i < ember_count; i++) {
        float life = ember_lifetimes[i];
        float max_life = max(ember_max_lifetimes[i], EPS);
        float age_t = saturate(life / max_life);
        float fade = (1.0 - age_t) * smoothstep(0.0, 0.12, age_t);
        if (fade <= EPS) {
            continue;
        }

        float3 ep = ember_positions[i] - ro;
        float t_proj = dot(ep, rd);
        if (t_proj <= EPSILON || t_proj >= closest_t) {
            continue;
        }

        float3 closest_pt = ro + rd * t_proj;
        float dist_to_ray = length(ember_positions[i] - closest_pt);
        float radius = ember_sizes[i] * (1.0 - 0.4 * age_t);
        float glow = exp(-(dist_to_ray * dist_to_ray) / max(radius * radius * 0.25, EPS * EPS));
        float3 ember_col = lerp(float3(1.0, 0.25, 0.02), float3(1.0, 0.88, 0.35), 1.0 - age_t);
        color += ember_col * glow * fade * flicker;
    }

    image[tid] = float4(saturate(color), 1.0);
}