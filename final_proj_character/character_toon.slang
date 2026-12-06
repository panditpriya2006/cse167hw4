// Cel-shaded character + inverted-hull outlines + dynamic fire reflection.

StructuredBuffer<float3> vertices;
StructuredBuffer<float3> vertex_normals;
uniform float4x4 MVP;
uniform float4x4 model_matrix;
uniform float3x3 normal_matrix;    // inverse transpose of model_matrix's 3x3
uniform float4x4 view_projection;  // clip_projection @ view (outline pass)

uniform float3 light_dir;          // unit vector toward main key light
uniform float3 light_color;
uniform float3 camera_position;

// Dynamic fire light uniforms
uniform float3 fire_pos;           // world position of fire core (e.g. (0.0, 0.25, -0.85))
uniform float3 fire_color;         // warm orange-gold firelight RGB
uniform float fire_intensity;      // animated buildup * flicker strength

// Per-part material (Kd is linear RGB; Python converts it from sRGB)
uniform float3 Kd;
uniform float3 Ks;
uniform float exponent;

// Cel-shading controls
uniform float3 band_levels;        // light intensity: (shadow, mid, lit)
uniform float2 band_thresholds;    // n.l cut-offs: shadow|mid, mid|lit
uniform float highlight_threshold; // cut-off on the Blinn-Phong term

// Outline controls
uniform float outline_scale;       // world offset per unit clip.w (= px * 2s / height)
uniform float3 outline_color;

struct VertexOutput {
    float4 position : SV_Position;
    float3 world_position : TEXCOORD0;
    float3 world_normal : TEXCOORD1;
};

[shader("vertex")]
VertexOutput vertex_main(uint vid : SV_VertexID) {
    VertexOutput output;
    float3 v = vertices[vid];
    output.position = mul(MVP, float4(v, 1.0));
    output.world_position = mul(model_matrix, float4(v, 1.0)).xyz;
    output.world_normal = normalize(mul(normal_matrix, vertex_normals[vid]));
    return output;
}

float aa_step(float edge, float x) {
    float w = max(fwidth(x), 1e-4);
    return smoothstep(edge - 0.5 * w, edge + 0.5 * w, x);
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_Target {
    float3 n = normalize(input.world_normal);
    float3 l = normalize(light_dir);
    float3 v = normalize(camera_position - input.world_position);

    if (dot(n, v) < 0.0) {
        n = -n;
    }

    // 1. Main cel-shaded diffuse + highlight
    float n_dot_l = dot(n, l);
    float intensity = lerp(band_levels.x, band_levels.y,
                           aa_step(band_thresholds.x, n_dot_l));
    intensity = lerp(intensity, band_levels.z,
                     aa_step(band_thresholds.y, n_dot_l));
    float3 color = Kd * light_color * intensity;

    float3 h = normalize(l + v);
    float spec = pow(max(dot(n, h), 0.0), exponent);
    float highlight = aa_step(highlight_threshold, spec) * aa_step(0.0, n_dot_l);
    color += Ks * light_color * highlight;

    // 2. Dynamic fire reflection (back-bounce, rim glow, and glossy highlight)
    float3 to_fire = fire_pos - input.world_position;
    float fire_dist = max(length(to_fire), 1e-3);
    float3 l_fire = to_fire / fire_dist;
    float atten = 1.0 / (1.0 + 0.35 * fire_dist * fire_dist);

    float n_dot_fire = dot(n, l_fire);
    float fire_band = lerp(0.0, 0.55, aa_step(-0.15, n_dot_fire));
    fire_band = lerp(fire_band, 1.0, aa_step(0.35, n_dot_fire));

    float ndotv = saturate(dot(n, v));
    float rim_raw = pow(1.0 - ndotv, 2.5) * saturate(n_dot_fire * 0.6 + 0.5);
    float rim_cel = lerp(0.0, 0.5, aa_step(0.18, rim_raw));
    rim_cel = lerp(rim_cel, 1.0, aa_step(0.45, rim_raw));

    float3 h_fire = normalize(l_fire + v);
    float fire_spec = pow(max(dot(n, h_fire), 0.0), exponent);
    float fire_hl = aa_step(highlight_threshold, fire_spec) * aa_step(0.0, n_dot_fire);

    float3 fire_bounce = (Kd * fire_band * 0.65 + rim_cel * 0.85 + Ks * fire_hl * 0.9)
                         * fire_color * fire_intensity * atten;
    color += fire_bounce;

    return float4(color, 1.0);
}

struct OutlineOutput {
    float4 position : SV_Position;
};

[shader("vertex")]
OutlineOutput outline_vertex_main(uint vid : SV_VertexID) {
    float3 v = vertices[vid];
    float3 world_position = mul(model_matrix, float4(v, 1.0)).xyz;
    float3 world_normal = normalize(mul(normal_matrix, vertex_normals[vid]));
    float w = mul(view_projection, float4(world_position, 1.0)).w;
    world_position += world_normal * (outline_scale * w);
    OutlineOutput output;
    output.position = mul(view_projection, float4(world_position, 1.0));
    return output;
}

[shader("fragment")]
float4 outline_fragment_main(OutlineOutput input) : SV_Target {
    return float4(outline_color, 1.0);
}