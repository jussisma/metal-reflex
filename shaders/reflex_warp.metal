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
    float inv_zoom;
    float fg_lock_depth_m;
    // v1.0: MV+Depth character-only foreground lock.
    uint has_mv;
    float mv_scale_x;
    float mv_scale_y;
    float fg_static_mv_max_px;
    // v1.1: host-precomputed trig, inverse tangents, raw-NDC fg cutoff and
    // squared static-MV ceiling (zero per-pixel trig / divisions / sqrt).
    float cos_yaw;
    float sin_yaw;
    float cos_pitch;
    float sin_pitch;
    float inv_tan_x;
    float inv_tan_y;
    float fg_lock_ndc;
    float fg_static_mv_max_px_sq;
    uint has_translation;
    uint pad0;
    uint pad1;
    uint pad2;
};

static_assert(sizeof(ReflexWarpUniforms) == 128, "ReflexWarpUniforms size must match host");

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

// v1.0/v1.1 MV+Depth character-only foreground lock predicate.
// A near pixel (view_z <= fg_lock_depth_m) qualifies as an anchored foreground
// character only when its screen-space motion magnitude is at or below
// fg_static_mv_max_px. The near road/ground plane has large camera-parallax
// motion vectors and therefore stays unlocked, warping continuously with the
// background across the depth contour (zero tearing).
// v1.1: zero divisions (raw NDC cutoff comparison) and zero sqrt (squared MV
// ceiling); far background pixels never touch mv_in.
static inline bool reflex_is_fg_locked_fast(
    int2 q,
    int2 ddims,
    texture2d<float, access::read> depth_in,
    texture2d<float, access::sample> mv_in,
    constant ReflexWarpUniforms &u
) {
    q = clamp(q, int2(0, 0), ddims - 1);
    const float raw_d = depth_in.read(uint2(q)).r;
    const bool near_d = (u.depth_reversed_z != 0u)
        ? (raw_d >= u.fg_lock_ndc)
        : (raw_d <= u.fg_lock_ndc);
    if (!near_d) return false;
    if (u.has_mv != 0u) {
        constexpr sampler nearest_s(
            coord::normalized, address::clamp_to_edge, filter::nearest);
        const float2 quv = (float2(q) + 0.5f) /
                           float2((float)ddims.x, (float)ddims.y);
        const float2 mv_uv = mv_in.sample(nearest_s, quv).xy *
                             float2(u.mv_scale_x, u.mv_scale_y);
        const float2 mv_px = mv_uv * float2((float)u.width, (float)u.height);
        if (!(dot(mv_px, mv_px) <= u.fg_static_mv_max_px_sq)) return false;
    }
    return true;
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
    texture2d<float, access::sample> mv_in [[texture(4)]],
    constant ReflexWarpUniforms &u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 ltg [[thread_position_in_threadgroup]],
    uint2 tgrid [[threadgroup_position_in_grid]]
) {
    threadgroup uint8_t tg_fg[18][18];
    threadgroup atomic_uint tg_fg_count;

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);

    const float2 inv_size = 1.0f / float2((float)u.width, (float)u.height);
    const int2 ddims = int2((int)depth_in.get_width(), (int)depth_in.get_height());
    const float2 ddims_f = float2((float)ddims.x, (float)ddims.y);

    // v0.7/v0.8 foreground-anchored lock (3rd-person avatar / 1st-person viewmodel):
    // pixels closer than fg_lock_depth_m stay locked to their screen anchor while
    // camera reprojection never drags or shakes a centered foreground character.
    // v0.8: pixels on the 1-2 px foreground/background boundary compute a smooth
    // 3x3 coverage alpha so the silhouette is anti-aliased instead of a 1-px
    // staircase. Verified foreground interior pixels (coverage == 1) still take
    // the bit-exact locked fast path.
    const bool fg_lock_on = (u.has_depth != 0u && u.fg_lock_depth_m > 0.0f);
    const float inv_zoom = (u.inv_zoom > 0.5f && u.inv_zoom < 1.0f) ? u.inv_zoom : 1.0f;

    // v1.1: cooperative 18x18 threadgroup SRAM tile cache for the foreground
    // lock predicate. Every threadgroup loads its depth-space bounding box once
    // (1.27 evals/thread instead of 9/thread) and shares whether any/all cells
    // are locked. All threads (including out-of-bounds threads of the final
    // partial 16x16 group) participate in the barriers below.
    int2 d_min = int2(0);
    int tile_count = 0;
    bool use_tg_fg = false;
    uint tile_fg_count = 0u;
    if (fg_lock_on) {
        const int2 tg_origin = int2(tgrid) * 16;
        const int2 tg_last = tg_origin + int2(15, 15);
        const float2 z_tg0 = ((float2(tg_origin) + 0.5f) * inv_size - 0.5f) * inv_zoom + 0.5f;
        const float2 z_tg1 = ((float2(tg_last) + 0.5f) * inv_size - 0.5f) * inv_zoom + 0.5f;
        d_min = clamp(int2(floor(z_tg0 * ddims_f)) - 1, int2(0), ddims - 1);
        const int2 d_max = clamp(int2(floor(z_tg1 * ddims_f)) + 1, int2(0), ddims - 1);
        use_tg_fg = (d_max.x - d_min.x < 18) && (d_max.y - d_min.y < 18);
        if (use_tg_fg) {
            const int tile_w = d_max.x - d_min.x + 1;
            const int tile_h = d_max.y - d_min.y + 1;
            tile_count = tile_w * tile_h;
            const uint ti = ltg.y * 16u + ltg.x;
            if (ti == 0u) {
                atomic_store_explicit(&tg_fg_count, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint local_fg = 0u;
            for (uint k = ti; k < (uint)tile_count; k += 256u) {
                const int ix = (int)(k % (uint)tile_w);
                const int iy = (int)(k / (uint)tile_w);
                const bool locked = reflex_is_fg_locked_fast(
                    d_min + int2(ix, iy), ddims, depth_in, mv_in, u);
                tg_fg[iy][ix] = locked ? (uint8_t)1 : (uint8_t)0;
                if (locked) local_fg += 1u;
            }
            if (local_fg > 0u) {
                atomic_fetch_add_explicit(&tg_fg_count, local_fg, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tile_fg_count = atomic_load_explicit(&tg_fg_count, memory_order_relaxed);
        }
    }

    if (gid.x >= u.width || gid.y >= u.height) return;

    float2 uv = (float2(gid) + 0.5f) * inv_size;
    const float2 uv_zoomed = (uv - 0.5f) * inv_zoom + 0.5f;

    bool fg_blend_active = false;
    float fg_alpha = 0.0f;
    float3 fg_rgb = float3(0.0f);

    if (fg_lock_on) {
        const int2 fdp = clamp(
            int2(floor(uv_zoomed * ddims_f)),
            int2(0, 0), ddims - 1);
        int fg_taps = 0;
        bool have_taps = false;
        if (use_tg_fg) {
            if (tile_fg_count == 0u) {
                fg_taps = 0;
                have_taps = true;
            } else if (tile_fg_count == (uint)tile_count) {
                fg_taps = 9;
                have_taps = true;
            }
        }
        if (!have_taps) {
            for (int oy = -1; oy <= 1; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    const int2 q = clamp(fdp + int2(ox, oy), int2(0, 0), ddims - 1);
                    bool locked;
                    if (use_tg_fg) {
                        locked = tg_fg[q.y - d_min.y][q.x - d_min.x] != 0u;
                    } else {
                        locked = reflex_is_fg_locked_fast(q, ddims, depth_in, mv_in, u);
                    }
                    if (locked) fg_taps++;
                }
            }
        }
        fg_alpha = (float)fg_taps / 9.0f;
        if (fg_alpha >= 0.99999f) {
            // Deep foreground interior: 100% screen-anchored at matching inv_zoom
            // so foreground and background never exhibit a zoom-scale seam.
            half3 locked_rgb = half3(color_in.sample(lin, uv_zoomed).rgb);
            if (u.has_ui != 0u && gid.x < ui_tex.get_width() && gid.y < ui_tex.get_height()) {
                const float4 ui = ui_tex.read(gid);
                if (ui.a >= 0.999999f) {
                    color_out.write(float4(ui.rgb, 1.0f), gid);
                    return;
                }
                if (ui.a > 0.0f) {
                    const half ui_a = half(ui.a);
                    locked_rgb = half3(ui.rgb) * ui_a + locked_rgb * (1.0h - ui_a);
                }
            }
            color_out.write(float4(float3(locked_rgb), 1.0f), gid);
            return;
        }
        if (fg_taps > 0) {
            // Boundary pixel: average the locked foreground colors over the
            // foreground taps in the 3x3 neighborhood. The foreground layer is
            // screen-anchored, so this is the anti-aliased foreground coverage
            // contribution to be mixed over the warped background below.
            float3 fg_sum = float3(0.0f);
            for (int oy = -1; oy <= 1; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    const int2 q = clamp(fdp + int2(ox, oy), int2(0, 0), ddims - 1);
                    bool locked;
                    if (use_tg_fg) {
                        locked = tg_fg[q.y - d_min.y][q.x - d_min.x] != 0u;
                    } else {
                        locked = reflex_is_fg_locked_fast(q, ddims, depth_in, mv_in, u);
                    }
                    if (locked) {
                        const float2 quv = (float2(q) + 0.5f) / ddims_f;
                        fg_sum += color_in.sample(lin, quv).rgb;
                    }
                }
            }
            fg_rgb = fg_sum / (float)fg_taps;
            fg_blend_active = true;
        }
    }

    float2 ndc = uv * 2.0f - 1.0f; // [-1, 1], +x right, +y down

    // v0.6 dynamic overscan zoom: scale NDC rays slightly inward around optical
    // center so rotated rays remain strictly inside [0, 1]^2 (zero OOB streaks).
    ndc *= inv_zoom;

    // Ray in new camera space (+z forward)
    float3 r = normalize(float3(ndc.x * u.tan_half_fov_x, ndc.y * u.tan_half_fov_y, 1.0f));

    // Rotate ray from new camera space into old camera space: R_y(+delta_yaw) * R_x(+delta_pitch) * r
    // v1.1: host-precomputed trig (zero per-pixel sin/cos).
    const float cp = u.cos_pitch;
    const float sp = u.sin_pitch;
    const float3 rp = float3(r.x, cp * r.y - sp * r.z, sp * r.y + cp * r.z);

    const float cy = u.cos_yaw;
    const float sy = u.sin_yaw;
    const float3 d = float3(cy * rp.x + sy * rp.z, rp.y, -sy * rp.x + cy * rp.z);

    const float inv_tan_x = u.inv_tan_x;
    const float inv_tan_y = u.inv_tan_y;

    // Rotational lookup (also the fallback when no depth is supplied)
    float inv_z = 1.0f / max(d.z, 1e-4f);
    float2 old_uv = float2((d.x * inv_z) * inv_tan_x, (d.y * inv_z) * inv_tan_y) * 0.5f + 0.5f;

    float depth_expected = 0.0f;
    if (u.has_depth != 0u && u.has_translation != 0u) {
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

    const int2 cpx = clamp(
        int2(floor(clamped * ddims_f)),
        int2(0, 0), ddims - 1);

    float4 c;
    float z_ref = 0.0f;

    if (u.has_depth == 0u) {
        c = color_in.sample(lin, clamped);
    } else if (u.has_translation == 0u) {
        // v1.1 pure rotational warp fast path: the rotational projection is
        // exact and depth-independent, so no translation solver, depth-gradient
        // or parallax hypothesis search is needed. Only the locked-foreground
        // footprint guard requires a single raw-NDC depth test.
        bool bg_into_fg = false;
        if (fg_lock_on && !oob) {
            bg_into_fg = reflex_is_fg_locked_fast(cpx, ddims, depth_in, mv_in, u);
        }
        if (bg_into_fg) {
            float2 dir = old_uv - uv;
            float dlen = length(dir);
            float2 step_uv = (dlen > 1e-5f) ? (dir / dlen) * inv_size * 4.0f : float2(inv_size.x * 4.0f, 0.0f);
            bool recovered = false;
            for (int step_i = 1; step_i <= 12; ++step_i) {
                float2 cand1 = clamp(old_uv + step_uv * float(step_i), float2(0.0f), float2(1.0f));
                int2 q1 = int2(floor(cand1 * ddims_f));
                if (!reflex_is_fg_locked_fast(q1, ddims, depth_in, mv_in, u)) {
                    c = color_in.sample(lin, cand1);
                    recovered = true;
                    break;
                }
                float2 cand2 = clamp(uv - step_uv * float(step_i), float2(0.0f), float2(1.0f));
                int2 q2 = int2(floor(cand2 * ddims_f));
                if (!reflex_is_fg_locked_fast(q2, ddims, depth_in, mv_in, u)) {
                    c = color_in.sample(lin, cand2);
                    recovered = true;
                    break;
                }
            }
            if (!recovered) c = color_in.sample(lin, uv);
        } else {
            c = color_in.sample(lin, clamped);
        }
    } else {
        // Translational reprojection path.
        const float raw_ref = reflex_read_depth_px(depth_in, cpx, ddims);
        z_ref = reflex_decode_depth(raw_ref, u);
        bool edge_discontinuity = false;

        // 3x3 depth gradient: fast raw-NDC min/max rejection first; only decode
        // the two extremes when the neighborhood actually varies in depth.
        if (!oob) {
            float rmin = raw_ref;
            float rmax = raw_ref;
            for (int oy = -1; oy <= 1; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    if (ox == 0 && oy == 0) continue;
                    const float rq = reflex_read_depth_px(depth_in, cpx + int2(ox, oy), ddims);
                    rmin = min(rmin, rq);
                    rmax = max(rmax, rq);
                }
            }
            if (rmax - rmin > 1e-5f) {
                const float za = reflex_decode_depth(rmin, u);
                const float zb = reflex_decode_depth(rmax, u);
                const float zmin = min(za, zb);
                const float zmax = max(za, zb);
                const float span = (zmax - zmin) / max(z_ref, 1e-4f);
                edge_discontinuity = (span > 0.035f);
            }
            if (depth_expected > 1e-4f &&
                fabs(z_ref - depth_expected) > 0.02f * max(z_ref, 1e-4f)) {
                // Fixed-point solve landed in an occluded/disoccluded region:
                // resolve the surface with the 3x3 hypothesis search below.
                edge_discontinuity = true;
            }
        }

        if (fg_lock_on && !oob &&
            reflex_is_fg_locked_fast(cpx, ddims, depth_in, mv_in, u)) {
            // Background pixel warped into the locked foreground character's footprint:
            // never copy character pixels into the background; step outward along the
            // warp displacement to recover the adjacent unoccluded background surface.
            // v1.0: candidates are rejected only when they are truly locked foreground
            // (depth + static MV), so moving near-road pixels are never skipped.
            float2 dir = old_uv - uv;
            float dlen = length(dir);
            float2 step_uv = (dlen > 1e-5f) ? (dir / dlen) * inv_size * 4.0f : float2(inv_size.x * 4.0f, 0.0f);
            bool recovered = false;
            for (int step_i = 1; step_i <= 12; ++step_i) {
                float2 cand1 = clamp(old_uv + step_uv * float(step_i), float2(0.0f), float2(1.0f));
                int2 q1 = int2(floor(cand1 * ddims_f));
                if (!reflex_is_fg_locked_fast(q1, ddims, depth_in, mv_in, u)) {
                    c = color_in.sample(lin, cand1);
                    recovered = true;
                    break;
                }
                float2 cand2 = clamp(uv - step_uv * float(step_i), float2(0.0f), float2(1.0f));
                int2 q2 = int2(floor(cand2 * ddims_f));
                if (!reflex_is_fg_locked_fast(q2, ddims, depth_in, mv_in, u)) {
                    c = color_in.sample(lin, cand2);
                    recovered = true;
                    break;
                }
            }
            if (!recovered) c = color_in.sample(lin, uv);
        } else if (edge_discontinuity) {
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
                        int2(floor(cuv * ddims_f)),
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
                int2(floor(gclamped * ddims_f)),
                int2(0, 0), ddims - 1);
            half3 acc = half3(0.0h);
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
                        const float2 quv = (float2(q) + 0.5f) / ddims_f;
                        acc += half3(color_in.sample(lin, quv).rgb) * half(w);
                        wsum += w;
                    }
                }
            }
            if (wsum > 1e-5f) {
                c = float4(float3(acc / half(wsum)), 1.0f);
            } else {
                c = color_in.sample(lin, gclamped);
            }
        } else {
            c = color_in.sample(lin, clamped);
        }
    }

    if (oob) {
        // v0.6 mirrored-repeat + soft directional blur fallback for any residual
        // out-of-bounds strip (e.g. when auto_overscan is off or warp exceeds cap).
        // Unlike clamp_to_edge (which repeats a single 1-pixel column horizontally),
        // mirrored reflection preserves spatial frequency and texture variation,
        // and progressive blur + mild edge feather hides the seam naturally.
        constexpr sampler mir(coord::normalized, address::mirrored_repeat, filter::linear);
        const float oob_x = max(0.0f, max(-old_uv.x, old_uv.x - 1.0f));
        const float oob_y = max(0.0f, max(-old_uv.y, old_uv.y - 1.0f));
        const float oob_dist = max(oob_x, oob_y);
        const float blur_px = clamp(1.5f + oob_dist * float(u.width) * 0.25f, 1.5f, 8.0f);
        const float2 step = inv_size * blur_px;

        half3 acc = half3(color_in.sample(mir, old_uv).rgb) * 0.30h;
        acc += half3(color_in.sample(mir, old_uv + float2(step.x, 0.0f)).rgb) * 0.14h;
        acc += half3(color_in.sample(mir, old_uv - float2(step.x, 0.0f)).rgb) * 0.14h;
        acc += half3(color_in.sample(mir, old_uv + float2(0.0f, step.y)).rgb) * 0.14h;
        acc += half3(color_in.sample(mir, old_uv - float2(0.0f, step.y)).rgb) * 0.14h;
        acc += half3(color_in.sample(mir, old_uv + float2(step.x, step.y) * 0.7f).rgb) * 0.07h;
        acc += half3(color_in.sample(mir, old_uv - float2(step.x, step.y) * 0.7f).rgb) * 0.07h;

        // Subtle vignette darkening only at deeper OOB excursions so edges stay unobtrusive.
        const float feather = 1.0f - saturate(oob_dist * 4.0f) * 0.12f;
        c = float4(float3(acc * half(feather)), 1.0f);
    }

    float3 rgb = c.rgb;

    // v0.8 soft 2-pixel silhouette feathering on the foreground/background boundary.
    if (fg_blend_active) {
        rgb = fg_rgb * fg_alpha + rgb * (1.0f - fg_alpha);
    }

    // Crisp HUD/reticle/minimap overlay: 1:1 screen-space read AFTER the warp.
    if (u.has_ui != 0u) {
        if (gid.x < ui_tex.get_width() && gid.y < ui_tex.get_height()) {
            const float4 ui = ui_tex.read(gid);
            if (ui.a >= 0.999999f) {
                color_out.write(float4(ui.rgb, 1.0f), gid);
                return;
            }
            if (ui.a > 0.0f) {
                const half ui_a = half(ui.a);
                const half3 blended = half3(ui.rgb) * ui_a + half3(rgb) * (1.0h - ui_a);
                rgb = float3(blended);
            }
        }
    }

    color_out.write(float4(rgb, 1.0f), gid);
}

// ---------------------------------------------------------------------------
// v0.5: GPU camera-motion estimator from engine motion vectors.
//
// Grid is fixed at 32x18 = 576 samples (single 576-thread threadgroup so all
// samples share threadgroup memory for robust trimming). mv_tex stores
// (previous_uv - current_uv) in raw units; multiplying by mv_scale_x/y yields
// UV shift. The kernel writes the trimmed mean screen-space UV shift
// (mean_du, mean_dv) AND the FOV-exact per-sample rotation mean (robust for wide
// FOV and arbitrary occluder subsets). Near foreground depths are rejected when
// a depth texture is supplied.
// ---------------------------------------------------------------------------
#define REFLEX_MV_MAX_SAMPLES 576u

struct ReflexMvUniforms {
    uint width;
    uint height;
    uint grid_cols;
    uint grid_rows;
    float mv_scale_x;
    float mv_scale_y;
    float fov_y_rad;
    float aspect;
    uint has_depth;
    uint depth_reversed_z;
    uint pad0;
    uint pad1;
};

struct ReflexMvResult {
    float mean_du;
    float mean_dv;
    float mean_yaw_rad;
    float mean_pitch_rad;
    float valid_fraction;
    uint valid_count;
    uint total_count;
    float center_nearness_p80;
    float suggested_fg_lock_ndc;
    uint pad0;
};

static inline float reflex_wrap_pi(float a) {
    return a - 6.28318530718f * floor((a + 3.14159265359f) / 6.28318530718f);
}

static inline void reflex_reduce_f4_tg(
    threadgroup float4 *a,
    uint tid,
    uint n
) {
    for (uint stride = 1u; stride < n; stride <<= 1) {
        if ((tid & ((stride << 1) - 1u)) == 0u && tid + stride < n) {
            a[tid] = a[tid] + a[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline void reflex_reduce_f1_tg(
    threadgroup float *a,
    uint tid,
    uint n
) {
    for (uint stride = 1u; stride < n; stride <<= 1) {
        if ((tid & ((stride << 1) - 1u)) == 0u && tid + stride < n) {
            a[tid] = a[tid] + a[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void reflex_estimate_camera_mv(
    texture2d<float, access::read> mv_tex [[texture(0)]],
    texture2d<float, access::read> depth_tex [[texture(1)]],
    constant ReflexMvUniforms &u [[buffer(0)]],
    device ReflexMvResult *out [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    threadgroup float2 s_mv[REFLEX_MV_MAX_SAMPLES];
    threadgroup float2 s_ang[REFLEX_MV_MAX_SAMPLES];
    // Nearness >= 0 for valid samples; negative marks an invalid sample.
    threadgroup float s_nearness[REFLEX_MV_MAX_SAMPLES];
    threadgroup float4 s_red[REFLEX_MV_MAX_SAMPLES];
    threadgroup float s_red1[REFLEX_MV_MAX_SAMPLES];
    threadgroup atomic_uint s_hist[256];
    threadgroup atomic_uint s_center_hist[256];
    threadgroup atomic_uint s_center_count;
    threadgroup float s_params[4];
    threadgroup float s_fg[2];

    const uint total = u.grid_cols * u.grid_rows;
    const uint tid = gid.y * u.grid_cols + gid.x;
    if (tid < 256u) {
        atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&s_center_hist[tid], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        atomic_store_explicit(&s_center_count, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float2 uv = (float2(gid) + 0.5f) /
                      float2((float)u.grid_cols, (float)u.grid_rows);
    const int mw = (int)u.width;
    const int mh = (int)u.height;
    int2 mp = int2(floor(uv * float2((float)mw, (float)mh)));
    mp = clamp(mp, int2(0, 0), int2(mw - 1, mh - 1));
    const float2 raw = mv_tex.read(uint2(mp)).xy;
    const float2 mv = raw * float2(u.mv_scale_x, u.mv_scale_y);

    float nearness = 0.5f;
    bool depth_ok = true;
    if (u.has_depth != 0u) {
        const int dw = (int)depth_tex.get_width();
        const int dh = (int)depth_tex.get_height();
        int2 dp = int2(floor(uv * float2((float)dw, (float)dh)));
        dp = clamp(dp, int2(0, 0), int2(dw - 1, dh - 1));
        const float d = depth_tex.read(uint2(dp)).r;
        depth_ok = isfinite(d);
        nearness = (u.depth_reversed_z != 0u) ? d : (1.0f - d);
        if (depth_ok) {
            const uint bin = (uint)clamp((int)floor(nearness * 256.0f), 0, 255);
            atomic_fetch_add_explicit(&s_hist[bin], 1u, memory_order_relaxed);
            // v0.8: collect the central 30% character window samples
            // (uv.x in [0.35, 0.65], uv.y in [0.30, 0.85]).
            if (uv.x >= 0.35f && uv.x <= 0.65f &&
                uv.y >= 0.30f && uv.y <= 0.85f) {
                atomic_fetch_add_explicit(&s_center_hist[bin], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&s_center_count, 1u, memory_order_relaxed);
            }
        }
    }

    // Per-sample exact rotation from this pixel's screen ray to its old ray.
    const float tan_y = tan(u.fov_y_rad * 0.5f);
    const float tan_x = tan_y * u.aspect;
    const float2 cur_uv = uv;
    const float2 old_uv = cur_uv + mv;
    const float2 ndc_cur = cur_uv * 2.0f - 1.0f;
    const float2 ndc_old = old_uv * 2.0f - 1.0f;
    const float3 r = normalize(float3(ndc_cur.x * tan_x, ndc_cur.y * tan_y, 1.0f));
    const float3 d = normalize(float3(ndc_old.x * tan_x, ndc_old.y * tan_y, 1.0f));

    const float R = sqrt(r.y * r.y + r.z * r.z);
    const float dy_clamped = clamp(d.y, -R, R);
    const float pitch = acos(dy_clamped / max(R, 1e-6f)) - atan2(r.z, r.y);
    const float sp = sin(pitch);
    const float cp = cos(pitch);
    const float rpz = sp * r.y + cp * r.z;
    const float yaw = reflex_wrap_pi(atan2(rpz, r.x) - atan2(d.z, d.x));

    const bool valid_base = isfinite(mv.x) && isfinite(mv.y) &&
                            isfinite(yaw) && isfinite(pitch) && depth_ok;
    s_mv[tid] = mv;
    s_ang[tid] = float2(yaw, pitch);
    s_nearness[tid] = valid_base ? nearness : -1.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float depth_threshold = 1.0e30f;
        float center_p80 = 0.0f;
        float suggested_ndc = 0.0f;
        if (u.has_depth != 0u) {
            uint depth_count = 0u;
            for (uint b = 0u; b < 256u; ++b) {
                depth_count += atomic_load_explicit(&s_hist[b], memory_order_relaxed);
            }
            float scene_median = 0.0f;
            if (depth_count > 0u) {
                const uint target = (depth_count + 1u) / 2u;
                uint cum = 0u;
                uint median_bin = 0u;
                for (uint b = 0u; b < 256u; ++b) {
                    cum += atomic_load_explicit(&s_hist[b], memory_order_relaxed);
                    if (cum >= target) {
                        median_bin = b;
                        break;
                    }
                }
                scene_median = ((float)median_bin + 0.5f) / 256.0f;
                depth_threshold = scene_median +
                    fmax(0.25f * fabs(scene_median), 0.0015f);
            }

            // v0.8: automatic central foreground character cluster detection
            // (histogram-only, parallel sampling keeps the kernel <0.05 ms).
            const uint ccount = atomic_load_explicit(
                &s_center_count, memory_order_relaxed);
            if (depth_count > 0u && ccount >= 8u) {
                const uint p80_target = (uint)ceil(0.80f * (float)ccount);
                const float gap = fmax(0.0015f, 0.25f * fabs(scene_median));
                const float threshold = scene_median + gap;
                int first_bin = (int)ceil(threshold * 256.0f - 0.5f);
                if (first_bin < 0) first_bin = 0;
                if (first_bin > 255) first_bin = 255;

                uint cum = 0u;
                uint p80_bin = 0u;
                bool p80_found = false;
                uint fg_count = 0u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint cnt = atomic_load_explicit(
                        &s_center_hist[b], memory_order_relaxed);
                    cum += cnt;
                    if (!p80_found && cum >= p80_target) {
                        p80_bin = b;
                        p80_found = true;
                    }
                    if ((int)b >= first_bin) fg_count += cnt;
                }
                center_p80 = ((float)p80_bin + 0.5f) / 256.0f;
                if (fg_count >= 5u &&
                    (float)fg_count >= 0.05f * (float)ccount) {
                    const uint med_target = (fg_count + 1u) / 2u;
                    uint fcum = 0u;
                    uint med_bin = (uint)first_bin;
                    for (uint b = (uint)first_bin; b < 256u; ++b) {
                        fcum += atomic_load_explicit(
                            &s_center_hist[b], memory_order_relaxed);
                        if (fcum >= med_target) {
                            med_bin = b;
                            break;
                        }
                    }
                    const float char_nearness = ((float)med_bin + 0.5f) / 256.0f;
                    if (char_nearness > threshold) {
                        // Cutoff nearness ~= 1 / 1.25 of character nearness
                        // (CLIP-space nearness ~= near_plane / z), decoded to raw
                        // depth NDC for the configured depth encoding.
                        const float cut_near = clamp(0.8f * char_nearness, 0.0f, 1.0f);
                        suggested_ndc = (u.depth_reversed_z != 0u)
                            ? cut_near : (1.0f - cut_near);
                    }
                }
            }
        }
        s_params[0] = depth_threshold;
        s_fg[0] = suggested_ndc;
        s_fg[1] = center_p80;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float depth_threshold = s_params[0];

    // Pass 1: mean/variance of depth-filtered samples (parallel reduction).
    const bool base_valid = s_nearness[tid] >= 0.0f &&
                            (!u.has_depth || s_nearness[tid] <= depth_threshold);
    s_red[tid] = base_valid
        ? float4(mv.x, mv.y, mv.x * mv.x, mv.y * mv.y)
        : float4(0.0f);
    s_red1[tid] = base_valid ? 1.0f : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    reflex_reduce_f4_tg(s_red, tid, total);
    reflex_reduce_f1_tg(s_red1, tid, total);

    if (tid == 0u) {
        const float4 sums = s_red[0];
        const uint base_count = (uint)round(s_red1[0]);
        if (base_count > 0u) {
            const float inv_base = 1.0f / (float)base_count;
            const float base_u = sums.x * inv_base;
            const float base_v = sums.y * inv_base;
            const float var_u = fmax(sums.z * inv_base - base_u * base_u, 0.0f);
            const float var_v = fmax(sums.w * inv_base - base_v * base_v, 0.0f);
            s_params[0] = base_u;
            s_params[1] = base_v;
            s_params[2] = fmax(2.5f * sqrt(var_u), 2.0e-5f);
            s_params[3] = fmax(2.5f * sqrt(var_v), 2.0e-5f);
        } else {
            s_params[0] = 0.0f;
            s_params[1] = 0.0f;
            s_params[2] = -1.0f;
            s_params[3] = -1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float base_u = s_params[0];
    const float base_v = s_params[1];
    const float thresh_u = s_params[2];
    const float thresh_v = s_params[3];

    // Pass 2: sigma-clipped trimmed mean of UV shift and exact angles.
    const bool keep = base_valid && thresh_u >= 0.0f &&
                      fabs(mv.x - base_u) <= thresh_u &&
                      fabs(mv.y - base_v) <= thresh_v;
    const float2 ang = s_ang[tid];
    s_red[tid] = keep ? float4(mv.x, mv.y, ang.x, ang.y) : float4(0.0f);
    s_red1[tid] = keep ? 1.0f : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    reflex_reduce_f4_tg(s_red, tid, total);
    reflex_reduce_f1_tg(s_red1, tid, total);

    if (tid == 0u) {
        const float4 sums = s_red[0];
        const uint kept = (uint)round(s_red1[0]);
        float out_du = base_u;
        float out_dv = base_v;
        float out_yaw = 0.0f;
        float out_pitch = 0.0f;
        uint out_count = 0u;
        if (kept > 0u) {
            const float inv_k = 1.0f / (float)kept;
            out_du = sums.x * inv_k;
            out_dv = sums.y * inv_k;
            out_yaw = sums.z * inv_k;
            out_pitch = sums.w * inv_k;
            out_count = kept;
        }
        out->mean_du = out_du;
        out->mean_dv = out_dv;
        out->mean_yaw_rad = out_yaw;
        out->mean_pitch_rad = out_pitch;
        out->valid_fraction = (total > 0u) ? ((float)out_count / (float)total) : 0.0f;
        out->valid_count = out_count;
        out->total_count = total;
        out->center_nearness_p80 = s_fg[1];
        out->suggested_fg_lock_ndc = s_fg[0];
        out->pad0 = 0u;
    }
}
