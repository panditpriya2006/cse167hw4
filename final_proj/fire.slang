static const float EPSILON = 1e-3;
static const float EPS = 1e-4;

// --- Reused from hw3_common.slang ---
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

// --- Multi-stop color ramp using lerp & smoothstep (HW1) ---
float3 fire_ramp(float heat) {
    heat = saturate(heat);
    float3 ember_brown  = float3(0.18, 0.03, 0.005);
    float3 deep_orange  = float3(0.78, 0.16, 0.01);
    float3 bright_amber = float3(1.00, 0.44, 0.04);
    float3 hot_gold     = float3(1.00, 0.76, 0.22);

    float3 col = lerp(ember_brown, deep_orange, smoothstep(0.05, 0.38, heat));
    col = lerp(col, bright_amber, smoothstep(0.38, 0.75, heat));
    col = lerp(col, hot_gold, smoothstep(0.75, 1.00, heat));
    return col;
}

// --- Analytic wave superposition (replaces fBm / domain warping) ---
float flame_wave_field(float2 p, float time) {
    float w1 = sin(p.x * 4.2 + time * 3.1 + sin(p.y * 2.5 - time * 4.2) * 1.35);
    float w2 = cos(p.x * 7.8 - time * 4.6 + p.y * 4.1);
    float w3 = sin((p.x * 1.9 + p.y * 3.4) * 3.2 - time * 5.8);
    float combined = 0.50 * w1 + 0.30 * w2 + 0.20 * w3;
    return saturate(0.5 + 0.5 * combined);
}

// --- Symplectic Euler particle integration patterned after hw4_1.slang ---
[shader("compute")]
[numthreads(64, 1, 1)]
void update_embers(
    uint tid : SV_DispatchThreadID,
    RWStructuredBuffer<float3> positions,
    RWStructuredBuffer<float3> velocities,
    RWStructuredBuffer<float> lifetimes,
    StructuredBuffer<float> max_lifetimes,
    StructuredBuffer<float3> spawn_positions,
    StructuredBuffer<float3> spawn_velocities,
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
        // Reset particle to its initial spawn state (deterministic, no hash RNG)
        pos = spawn_positions[tid];
        vel = spawn_velocities[tid];
        life = 0.0;
    } else {
        // Symplectic Euler update (HW4.1): update velocity first, then position
        float3 buoyancy = float3(0.0, 0.35, 0.0);
        vel += buoyancy * dt;
        pos += vel * dt;
        pos.x += sin(time * 4.0 + float(tid)) * 0.18 * dt;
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

    // Primary camera ray generation patterned after hw3_4.slang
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

    float3 color = float3(0.0, 0.0, 0.0);
    float closest_t = 1e9;

    // Optional placeholder AABB intersection from hw3_common.slang
    float3 pmin = placeholder_center - placeholder_half_extents;
    float3 pmax = placeholder_center + placeholder_half_extents;
    float t_box = closest_t;
    if (intersect_aabb_range(pmin, pmax, ro, rd, EPSILON, t_box)) {
        closest_t = t_box;
        color = float3(0.15, 0.15, 0.18) * flicker;
    }

    // Analytic ray-plane intersection at z = -0.85 (HW3)
    float fire_z = -0.85;
    if (abs(rd.z) > EPS) {
        float t_fire = (fire_z - ro.z) / rd.z;
        if (t_fire > EPSILON && t_fire < closest_t) {
            float3 fp = ro + rd * t_fire;
            float base_y = -0.95;

            // Smoothstep buildup envelope over 4 seconds (HW1)
            float build_t = smoothstep(0.0, 4.0, time);

            // Analytic flame silhouette envelope (center arch + side tongues)
            float center_weight = exp(-(fp.x * fp.x) / 0.95);
            float side_lobes = 0.22 * exp(-((abs(fp.x) - 0.85) * (abs(fp.x) - 0.85)) / 0.25);
            float arch = saturate(center_weight + side_lobes);

            float base_height = lerp(0.55, 1.15, build_t);
            float center_surge = lerp(0.0, 1.35, build_t) * arch;
            float local_max_h = base_height + center_surge;

            float h_norm = (fp.y - base_y) / max(local_max_h, EPS);

            if (h_norm >= -0.1 && h_norm <= 1.35) {
                float2 p = float2(fp.x * 1.4, max(h_norm, 0.0) * 1.6);
                float wave_main = flame_wave_field(p, time);
                float wave_detail = flame_wave_field(p * 2.1 + float2(1.3, -0.7), time * 1.35);

                float width_mask = 1.0 - smoothstep(1.25, 2.05, abs(fp.x));
                float vertical_fade = 1.0 - smoothstep(0.12, 1.05, h_norm - 0.35 * (wave_main - 0.45));
                float base_glow = smoothstep(-0.08, 0.15, h_norm);

                float heat = vertical_fade
                           * base_glow
                           * (0.65 * wave_main + 0.35 * wave_detail)
                           * width_mask
                           * lerp(0.95, 1.45, build_t * center_weight)
                           * flicker;

                if (heat > 0.02) {
                    float3 fcol = fire_ramp(heat * 1.15);
                    float alpha = saturate(heat * 1.65);
                    color = alpha_blend(color, float4(fcol, alpha));
                }
            }
        }
    }

    // Ray-to-point distance projection for ember glow (HW3 vector projection)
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
        float radius = ember_sizes[i] * 0.45 * (1.0 - 0.4 * age_t);
        float glow = exp(-(dist_to_ray * dist_to_ray) / max(radius * radius * 0.25, EPS * EPS));
        float3 ember_col = lerp(float3(0.9, 0.22, 0.01), float3(1.0, 0.65, 0.12), 1.0 - age_t);
        color += ember_col * glow * fade * 0.45 * flicker;
    }

    image[tid] = float4(saturate(color), 1.0);
}