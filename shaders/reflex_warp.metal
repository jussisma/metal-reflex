#include <metal_stdlib>
using namespace metal;

struct ReflexWarpUniforms {
    uint width;
    uint height;
    float delta_yaw_rad;
    float delta_pitch_rad;
    float tan_half_fov_x;
    float tan_half_fov_y;
    float delta_pos_x;
    float delta_pos_y;
    float delta_pos_z;
    float near_plane;
    float far_plane;
    uint depth_reversed_z;
    uint has_depth;
    uint has_ui;
    uint pad0;
    uint pad1;
};

// Convert NDC depth in [0,1] to positive view-space Z distance.
static inline float reflex_decode_depth(float d, constant ReflexWarpUniforms &u) {
    d = clamp(d, 0.0f, 1.0f);
    const float n = max(u.near_plane, 1e-5f);
    const float f = max(u.far_plane, n + 1e-4f);
    const float fn = f * n;
    const float range = f - n;
    float denom = (u.depth_reversed_z != 0u) ? (n + d * range) : (f - d * range);
    denom = max(denom, 1e-6f);
    return fn / denom;
}

static inline float reflex_read_depth(
    texture2d<float, access::read> depth_tex,
    float2 uv
) {
    const int dw = (int)depth_tex.get_width();
    const int dh = (int)depth_tex.get_height();
    int2 p = int2(floor(uv * float2((float)dw, (float)dh)));
    p = clamp(p, int2(0, 0), int2(dw - 1, dh - 1));
    return depth_tex.read(uint2(p)).r;
}

// Reflex 2: Late-latch camera reprojection warp with optional depth-aware
// translational reprojection and crisp post-warp UI compositing.
//
// Camera convention:
//   Old camera at origin looking +Z; new camera pose is related to old by
//   p_old = R_y(delta_yaw) * R_x(delta_pitch) * p_new + delta_pos.
//   depth_in stores NDC depth of the OLD rendered frame (R32Float).
//
// Backward mapping with translation solves for the old-scene point along the
// new pixel ray that satisfies the old depth buffer:
//   P_old(s) = delta_pos + s * R * ray_new
//   s <- (depth_z(project(P_old(s))) - delta_pos.z) / (R * ray_new).z
// Pure rotation is exact (depth-independent) and falls back cleanly when
// depth_in is not supplied.
kernel void reflex_frame_warp(
    texture2d<float, access::sample> color_in [[texture(0)]],
    texture2d<float, access::write> color_out [[texture(1)]],
    texture2d<float, access::read> depth_in [[texture(2)]],
    texture2d<float, access::read> ui_tex [[texture(3)]],
    constant ReflexWarpUniforms &u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);

    const float2 inv_size = 1.0f / float2((float)u.width, (float)u.height);
    float2 uv = (float2(gid) + 0.5f) * inv_size;
    float2 ndc = uv * 2.0f - 1.0f; // [-1, 1], +x right, +y down

    // Ray in new camera space (+z forward)
    float3 r = normalize(float3(ndc.x * u.tan_half_fov_x, ndc.y * u.tan_half_fov_y, 1.0f));

    // Rotate ray from new camera space into old camera space: R_y(+delta_yaw) * R_x(+delta_pitch) * r
    const float cp = cos(u.delta_pitch_rad);
    const float sp = sin(u.delta_pitch_rad);
    const float3 rp = float3(r.x, cp * r.y - sp * r.z, sp * r.y + cp * r.z);

    const float cy = cos(u.delta_yaw_rad);
    const float sy = sin(u.delta_yaw_rad);
    const float3 d = float3(cy * rp.x + sy * rp.z, rp.y, -sy * rp.x + cy * rp.z);

    const float inv_tan_x = 1.0f / max(u.tan_half_fov_x, 1e-6f);
    const float inv_tan_y = 1.0f / max(u.tan_half_fov_y, 1e-6f);

    // Rotational lookup (also the fallback when no depth is supplied)
    float inv_z = 1.0f / max(d.z, 1e-4f);
    float2 old_uv = float2((d.x * inv_z) * inv_tan_x, (d.y * inv_z) * inv_tan_y) * 0.5f + 0.5f;

    if (u.has_depth != 0u) {
        const float3 T = float3(u.delta_pos_x, u.delta_pos_y, u.delta_pos_z);
        const float dz = max(d.z, 1e-4f);

        // Initial surface estimate from the rotational projection.
        float z0 = reflex_decode_depth(reflex_read_depth(depth_in, old_uv), u);
        float s = (z0 - T.z) / dz;
        if (s > 0.0f) {
            // Two fixed-point refinements converge quickly for late-latch deltas.
            for (int iter = 0; iter < 2; ++iter) {
                const float3 p = T + s * d;
                if (p.z <= 1e-4f) break;
                const float2 puv = float2((p.x / p.z) * inv_tan_x, (p.y / p.z) * inv_tan_y) * 0.5f + 0.5f;
                if (puv.x < -0.25f || puv.x > 1.25f || puv.y < -0.25f || puv.y > 1.25f) break;
                const float z = reflex_decode_depth(reflex_read_depth(depth_in, puv), u);
                const float s_new = (z - T.z) / dz;
                if (!(s_new > 0.0f)) break;
                s = s_new;
            }
            const float3 p = T + s * d;
            if (p.z > 1e-4f) {
                old_uv = float2((p.x / p.z) * inv_tan_x, (p.y / p.z) * inv_tan_y) * 0.5f + 0.5f;
            }
        }
    }

    const bool oob = (old_uv.x < 0.0f || old_uv.x > 1.0f || old_uv.y < 0.0f || old_uv.y > 1.0f);
    const float2 clamped = clamp(old_uv, float2(0.0f), float2(1.0f));
    float4 c = color_in.sample(lin, clamped);

    if (oob) {
        // Directional edge-extension fill: pull colour inward from the valid
        // border along the exposure direction so newly revealed strips don't
        // streak or show hard clamp bands.
        const float2 step_uv = inv_size;
        float2 inward = float2((old_uv.x < 0.0f) ? 1.0f : ((old_uv.x > 1.0f) ? -1.0f : 0.0f),
                               (old_uv.y < 0.0f) ? 1.0f : ((old_uv.y > 1.0f) ? -1.0f : 0.0f));
        if (inward.x == 0.0f && inward.y == 0.0f) inward = float2(1.0f, 0.0f);
        const float2 lateral = float2(-inward.y, inward.x);
        const float2 lo = float2(0.0f);
        const float2 hi = float2(1.0f);

        float4 acc = c * 0.28f;
        acc += color_in.sample(lin, clamp(clamped + inward * step_uv * 1.0f, lo, hi)) * 0.20f;
        acc += color_in.sample(lin, clamp(clamped + inward * step_uv * 2.0f, lo, hi)) * 0.14f;
        acc += color_in.sample(lin, clamp(clamped + inward * step_uv * 3.0f, lo, hi)) * 0.08f;
        acc += color_in.sample(lin, clamp(clamped + lateral * step_uv, lo, hi)) * 0.15f;
        acc += color_in.sample(lin, clamp(clamped - lateral * step_uv, lo, hi)) * 0.15f;
        c = acc;
    }

    float3 rgb = c.rgb;

    // Crisp HUD/reticle/minimap overlay: 1:1 screen-space read AFTER the warp.
    if (u.has_ui != 0u) {
        if (gid.x < ui_tex.get_width() && gid.y < ui_tex.get_height()) {
            const float4 ui = ui_tex.read(gid);
            if (ui.a >= 0.999999f) {
                color_out.write(float4(ui.rgb, 1.0f), gid);
                return;
            }
            if (ui.a > 0.0f) {
                rgb = ui.rgb * ui.a + rgb * (1.0f - ui.a);
            }
        }
    }

    color_out.write(float4(rgb, 1.0f), gid);
}
