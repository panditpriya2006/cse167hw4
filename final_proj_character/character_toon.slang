// Cel-shaded character + inverted-hull outlines.
// Follows the HW2.7 conventions: no input layout, vertices pulled from
// StructuredBuffers with SV_VertexID through an index buffer, uniforms bound
// by name with ShaderCursor, linear RGB written to an rgba32_float target.

StructuredBuffer<float3> vertices;
StructuredBuffer<float3> vertex_normals;
uniform float4x4 MVP;
uniform float4x4 model_matrix;
uniform float3x3 normal_matrix;   // inverse transpose of model_matrix's 3x3
uniform float4x4 view_projection; // clip_projection @ view (outline pass)

uniform float3 light_dir;         // unit vector toward the light
uniform float3 light_color;
uniform float3 camera_position;

// Per-part material (Kd is linear RGB; Python converts it from sRGB)
uniform float3 Kd;
uniform float3 Ks;
uniform float exponent;

// Cel-shading controls
uniform float3 band_levels;       // light intensity: (shadow, mid, lit)
uniform float2 band_thresholds;   // n.l cut-offs: shadow|mid, mid|lit
uniform float highlight_threshold;// cut-off on the Blinn-Phong term

// Outline controls
uniform float outline_scale;      // world offset per unit clip.w (= px * 2s / height)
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

// Hard step with a one-pixel-wide transition so band edges are not jagged.
float aa_step(float edge, float x) {
    float w = max(fwidth(x), 1e-4);
    return smoothstep(edge - 0.5 * w, edge + 0.5 * w, x);
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_Target {
    float3 n = normalize(input.world_normal);
    float3 l = normalize(light_dir);
    float3 v = normalize(camera_position - input.world_position);
    // The meshes are closed and drawn with back faces culled, but keep the
    // normal facing the viewer in case a part is clipped by the near plane.
    if (dot(n, v) < 0.0) {
        n = -n;
    }

    // Quantized diffuse: three flat bands.
    float n_dot_l = dot(n, l);
    float intensity = lerp(band_levels.x, band_levels.y,
                           aa_step(band_thresholds.x, n_dot_l));
    intensity = lerp(intensity, band_levels.z,
                     aa_step(band_thresholds.y, n_dot_l));
    float3 color = Kd * light_color * intensity;

    // Hard-edged specular highlight (only on the lit side).
    float3 h = normalize(l + v);
    float spec = pow(max(dot(n, h), 0.0), exponent);
    float highlight = aa_step(highlight_threshold, spec) * aa_step(0.0, n_dot_l);
    color += Ks * light_color * highlight;

    return float4(color, 1.0);
}

struct OutlineOutput {
    float4 position : SV_Position;
};

// Inverted hull: push each vertex outward along its world-space normal.
// Scaling the push by clip.w keeps the outline a constant width in pixels
// (same trick as the HW4 particle billboards). The source buffers are not
// modified; the expansion happens only in this vertex shader.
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
