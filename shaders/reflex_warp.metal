#include <metal_stdlib>
using namespace metal;

struct ReflexWarpUniforms {
    uint width;
    uint height;
    float delta_yaw_rad;
    float delta_pitch_rad;
    float tan_half_fov_x;
    float tan_half_fov_y;
};

// Reflex 2: Late-latch rotational camera reprojection warp + edge disocclusion fill.
// Given a pixel on the NEW camera view (rotated by delta_yaw, delta_pitch), computes
// the corresponding ray in the OLD camera view, projects to old UV, and samples with
// soft edge-clamped inpainting when the new view exposes borders outside [0, 1].
kernel void reflex_frame_warp(
    texture2d<float, access::sample> color_in [[texture(0)]],
    texture2d<float, access::write> color_out [[texture(1)]],
    constant ReflexWarpUniforms &u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
    float2 ndc = uv * 2.0f - 1.0f; // [-1, 1], +x right, +y down

    // Ray in new camera space (+z forward)
    float3 r = normalize(float3(ndc.x * u.tan_half_fov_x, ndc.y * u.tan_half_fov_y, 1.0f));

    // Rotate ray from new camera space into old camera space: R_y(+delta_yaw) * R_x(+delta_pitch) * r
    float cp = cos(u.delta_pitch_rad);
    float sp = sin(u.delta_pitch_rad);
    float3 rp = float3(r.x, cp * r.y - sp * r.z, sp * r.y + cp * r.z);

    float cy = cos(u.delta_yaw_rad);
    float sy = sin(u.delta_yaw_rad);
    float3 ro = float3(cy * rp.x + sy * rp.z, rp.y, -sy * rp.x + cy * rp.z);

    float inv_z = 1.0f / max(ro.z, 1e-4f);
    float2 old_ndc = float2((ro.x * inv_z) / u.tan_half_fov_x, (ro.y * inv_z) / u.tan_half_fov_y);
    float2 old_uv = old_ndc * 0.5f + 0.5f;

    bool oob = (old_uv.x < 0.0f || old_uv.x > 1.0f || old_uv.y < 0.0f || old_uv.y > 1.0f);
    float2 clamped = clamp(old_uv, float2(0.0f), float2(1.0f));
    float4 c = color_in.sample(lin, clamped);

    if (oob) {
        // Lightweight multi-tap edge blur for newly exposed border strips so edges don't streak sharply.
        float2 px = 2.0f / float2(float(u.width), float(u.height));
        float4 c1 = color_in.sample(lin, clamp(clamped + float2(px.x, 0.0f), float2(0.0f), float2(1.0f)));
        float4 c2 = color_in.sample(lin, clamp(clamped - float2(px.x, 0.0f), float2(0.0f), float2(1.0f)));
        float4 c3 = color_in.sample(lin, clamp(clamped + float2(0.0f, px.y), float2(0.0f), float2(1.0f)));
        float4 c4 = color_in.sample(lin, clamp(clamped - float2(0.0f, px.y), float2(0.0f), float2(1.0f)));
        c = 0.4f * c + 0.15f * (c1 + c2 + c3 + c4);
    }

    color_out.write(float4(c.rgb, 1.0f), gid);
}
