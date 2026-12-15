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

static inline float reflex_read_depth_px(
    texture2d<float, access::read> depth_tex,
    int2 p,
    int2 dims
) {
    p = clamp(p, int2(0, 0), dims - 1);
    return depth_tex.read(uint2(p)).r;
}

// Reflex 2: Late-latch camera reprojection warp with optional depth-aware
// translational reprojection, foreground-protected bilateral edge handling and
// crisp post-warp UI compositing.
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
//
// v0.3 foreground protection:
//   A 3x3 depth gradient around the resolved old-frame sample detects
//   foreground/background silhouettes. On discontinuity pixels colour is
//   gathered with a 3x3 depth-similarity bilateral filter so foreground edges
//   never smear across background disocclusions during fast camera turns.
//   Out-of-bounds disocclusion strips use a bilateral directional edge fill
//   (spatial + depth similarity) instead of a plain clamp/extension.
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

    float depth_expected = 0.0f;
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
                depth_expected = p.z;
            }
        }
    }

    const bool oob = (old_uv.x < 0.0f || old_uv.x > 1.0f || old_uv.y < 0.0f || old_uv.y > 1.0f);
    const float2 clamped = clamp(old_uv, float2(0.0f), float2(1.0f));

    const int2 ddims = int2((int)depth_in.get_width(), (int)depth_in.get_height());
    const int2 cpx = clamp(
        int2(floor(clamped * float2((float)ddims.x, (float)ddims.y))),
        int2(0, 0), ddims - 1);

    float4 c;
    float z_ref = 0.0f;
    bool have_z_ref = false;
    bool edge_discontinuity = false;

    if (u.has_depth != 0u) {
        z_ref = reflex_decode_depth(reflex_read_depth_px(depth_in, cpx, ddims), u);
        have_z_ref = true;

        // 3x3 depth gradient: relative view-space Z span around the old sample.
        if (!oob) {
            float zmin = z_ref;
            float zmax = z_ref;
            for (int oy = -1; oy <= 1; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    if (ox == 0 && oy == 0) continue;
                    const float zq = reflex_decode_depth(
                        reflex_read_depth_px(depth_in, cpx + int2(ox, oy), ddims), u);
                    zmin = min(zmin, zq);
                    zmax = max(zmax, zq);
                }
            }
            const float span = (zmax - zmin) / max(z_ref, 1e-4f);
            edge_discontinuity = (span > 0.035f);
            if (depth_expected > 1e-4f &&
                fabs(z_ref - depth_expected) > 0.02f * max(z_ref, 1e-4f)) {
                // Fixed-point solve landed in an occluded/disoccluded region:
                // resolve the surface with the 3x3 hypothesis search below.
                edge_discontinuity = true;
            }
        }

        if (edge_discontinuity) {
            // Foreground protection on silhouettes: test each 3x3 depth
            // hypothesis against the old depth buffer and pick the nearest
            // consistent surface along the new view ray. This keeps foreground
            // edges attached to the foreground and lets disoccluded background
            // pixels resolve to the background depth behind the silhouette.
            const float3 T = float3(u.delta_pos_x, u.delta_pos_y, u.delta_pos_z);
            const float dz = max(d.z, 1e-4f);
            float best_z = 1e30f;
            float2 best_uv = clamped;
            bool found = false;
            for (int oy = -1; oy <= 1; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    const int2 q = clamp(cpx + int2(ox, oy), int2(0, 0), ddims - 1);
                    const float zc = reflex_decode_depth(reflex_read_depth_px(depth_in, q, ddims), u);
                    if (!(zc < best_z)) continue;
                    const float sc = (zc - T.z) / dz;
                    if (!(sc > 0.0f)) continue;
                    const float3 pc = T + sc * d;
                    const float2 cuv = float2((pc.x / pc.z) * inv_tan_x,
                                              (pc.y / pc.z) * inv_tan_y) * 0.5f + 0.5f;
                    if (cuv.x < 0.0f || cuv.x > 1.0f || cuv.y < 0.0f || cuv.y > 1.0f) continue;
                    const int2 qc = clamp(
                        int2(floor(cuv * float2((float)ddims.x, (float)ddims.y))),
                        int2(0, 0), ddims - 1);
                    const float zchk = reflex_decode_depth(
                        reflex_read_depth_px(depth_in, qc, ddims), u);
                    if (fabs(zchk - zc) <= 0.02f * max(zc, 1e-4f)) {
                        best_z = zc;
                        best_uv = cuv;
                        found = true;
                    }
                }
            }
            if (found) {
                old_uv = best_uv;
                z_ref = best_z;
                edge_discontinuity = true;
            }

            // Bilateral 3x3 colour gather around the resolved old-frame sample:
            // taps across the silhouette are rejected by depth similarity.
            const float2 gclamped = clamp(old_uv, float2(0.0f), float2(1.0f));
            const int2 gcpx = clamp(
                int2(floor(gclamped * float2((float)ddims.x, (float)ddims.y))),
                int2(0, 0), ddims - 1);
            float4 acc = float4(0.0f);
            float wsum = 0.0f;
            for (int oy = -1; oy <= 1; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    const int2 q = clamp(gcpx + int2(ox, oy), int2(0, 0), ddims - 1);
                    const float zq = reflex_decode_depth(reflex_read_depth_px(depth_in, q, ddims), u);
                    const float rel = fabs(zq - z_ref) / max(z_ref, 1e-4f);
                    const float depth_w = saturate(1.0f - rel / 0.06f);
                    const float spatial_w = (ox == 0 && oy == 0) ? 1.0f
                                          : ((ox == 0 || oy == 0) ? 0.6f : 0.35f);
                    const float w = spatial_w * depth_w;
                    if (w > 0.0f) {
                        const float2 quv = (float2(q) + 0.5f) /
                                           float2((float)ddims.x, (float)ddims.y);
                        acc += color_in.sample(lin, quv) * w;
                        wsum += w;
                    }
                }
            }
            c = (wsum > 1e-5f) ? (acc / wsum) : color_in.sample(lin, gclamped);
        } else {
            c = color_in.sample(lin, clamped);
        }
    } else {
        c = color_in.sample(lin, clamped);
    }

    if (oob) {
        // Bilateral edge-aware directional fill: pull colour inward from the
        // valid border along the exposure direction, weighting taps by spatial
        // falloff AND depth similarity so newly revealed background strips
        // don't smear adjacent foreground pixels.
        const float2 step_uv = inv_size;
        float2 inward = float2((old_uv.x < 0.0f) ? 1.0f : ((old_uv.x > 1.0f) ? -1.0f : 0.0f),
                               (old_uv.y < 0.0f) ? 1.0f : ((old_uv.y > 1.0f) ? -1.0f : 0.0f));
        if (inward.x == 0.0f && inward.y == 0.0f) inward = float2(1.0f, 0.0f);
        const float2 lateral = float2(-inward.y, inward.x);
        const float2 lo = float2(0.0f);
        const float2 hi = float2(1.0f);

        float4 acc = float4(0.0f);
        float wsum = 0.0f;

        // Center tap (clamped border pixel).
        {
            const float sw = 0.28f;
            acc += c * sw;
            wsum += sw;
        }

        const float spatial_w[5] = { 0.20f, 0.14f, 0.08f, 0.15f, 0.15f };
        const float2 taps[5] = {
            inward * step_uv * 1.0f,
            inward * step_uv * 2.0f,
            inward * step_uv * 3.0f,
            lateral * step_uv,
            -lateral * step_uv
        };
        for (int i = 0; i < 5; ++i) {
            const float2 tuv = clamp(clamped + taps[i], lo, hi);
            float w = spatial_w[i];
            if (have_z_ref) {
                const float zt = reflex_decode_depth(reflex_read_depth(depth_in, tuv), u);
                const float rel = fabs(zt - z_ref) / max(z_ref, 1e-4f);
                w *= saturate(1.0f - rel / 0.06f);
            }
            if (w > 0.0f) {
                acc += color_in.sample(lin, tuv) * w;
                wsum += w;
            }
        }
        c = (wsum > 1e-5f) ? (acc / wsum) : color_in.sample(lin, clamped);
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
