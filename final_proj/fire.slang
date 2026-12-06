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
        p = mul(rot, p * 2.07) + float2(13.7, 7.1);
        amp *= 0.5;
    }
    return val;
}

// Rich burnt-amber / deep-orange meme fire palette (less neon yellow, more smoky orange)
float3 fire_ramp(float heat) {
    heat = saturate(heat);
    float3 ember_brown = float3(0.18, 0.03, 0.005);
    float3 deep_orange = float3(0.78, 0.16, 0.01);
    float3 bright_amber = float3(1.0, 0.44, 0.04);
    float3 hot_gold = float3(1.0, 0.76, 0.22);

    float3 col = lerp(ember_brown, deep_orange, smoothstep(0.05, 0.38, heat));
    col = lerp(col, bright_amber, smoothstep(0.38, 0.75, heat));
    col = lerp(col, hot_gold, smoothstep(0.75, 1.0, heat));
    return col;
}

void respawn_ember(uint id, float time, out float3 pos, out float3 vel, out float life) {
    float r1 = hash11(float(id) * 1.13 + floor(time * 7.0));
    float r2 = hash11(float(id) * 2.71 + 19.3);
    float r3 = hash11(float(id) * 4.19 + 31.7);

    pos = float3(
        lerp(-1.4, 1.4, r1),
        lerp(-0.85, -0.1, r2 * 0.6),
        lerp(-1.3, -0.35, r3)
    );
    vel = float3(
        lerp(-0.25, 0.25, hash11(float(id) * 5.3 + r1)),
        lerp(0.55, 1.45, r2),
        lerp(-0.12, 0.12, r3)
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
        float swirl = sin(time * 4.0 + pos.y * 6.0 + float(tid)) * 0.45;
        vel.x = lerp(vel.x, swirl, saturate(dt * 2.2));
        vel.y += 0.3 * dt;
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

    // Pure pitch-black backdrop like the original meme
    float3 color = float3(0.0, 0.0, 0.0);
    float closest_t = 1e9;

    // Turbulent, domain-warped inferno behind Elmo
    float fire_z = -0.85;
    if (abs(rd.z) > EPS) {
        float t_fire = (fire_z - ro.z) / rd.z;
        if (t_fire > EPSILON && t_fire < closest_t) {
            float3 fp = ro + rd * t_fire;
            float base_y = -0.95;

            // Animate buildup from flat/low bed -> towering central inferno
            float raw_t = saturate(time / 4.0);
            float build_t = raw_t * raw_t * (3.0 - 2.0 * raw_t);

            // Broader center-biased arch with secondary side tongues
            float center_weight = exp(-(fp.x * fp.x) / 0.95);
            float side_lobes = 0.22 * exp(-((abs(fp.x) - 0.85) * (abs(fp.x) - 0.85)) / 0.25);
            float arch = saturate(center_weight + side_lobes);

            float base_height = lerp(0.55, 1.15, build_t);
            float center_surge = lerp(0.0, 1.35, build_t) * arch;
            float local_max_h = base_height + center_surge;

            float h_norm = (fp.y - base_y) / max(local_max_h, EPS);

            if (h_norm >= -0.1 && h_norm <= 1.35) {
                // Domain warping for organic, wispy flame tendrils
                float2 p = float2(fp.x * 2.3, max(h_norm, 0.0) * 2.1);
                float2 warp = float2(
                    fbm2D(p * 1.8 - float2(0.0, time * 1.35)) - 0.5,
                    fbm2D(p * 2.1 - float2(time * 0.4, time * 1.75)) - 0.5
                );
                float2 warped_p = p + warp * lerp(0.55, 0.95, saturate(h_norm));

                float n_main = fbm2D(warped_p * 2.4 - float2(0.0, time * 1.65));
                float n_fine = fbm2D(warped_p * 5.2 + float2(time * 0.45, -time * 2.2));
                // Dark smoke pockets carved into the flame body
                float smoke_carve = fbm2D(p * 3.1 + warp * 0.7 - float2(0.2, time * 1.1));

                float width_mask = 1.0 - smoothstep(1.25, 2.05, abs(fp.x));
                float vertical_fade = 1.0 - smoothstep(0.12, 1.05, h_norm - 0.42 * (n_main - 0.45));
                float base_glow = smoothstep(-0.08, 0.15, h_norm);

                float turbulence = (0.68 * n_main + 0.42 * n_fine) * smoothstep(0.24, 0.68, smoke_carve);
                float heat = vertical_fade
                           * base_glow
                           * turbulence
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

    // Subtle tiny sparks (kept faint so they don't look like big polka dots)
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