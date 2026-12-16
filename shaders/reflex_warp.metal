#include <metal_stdlib>
using namespace metal;

// v1.3: dead-code-eliminated PSO specialization via MTLFunctionConstantValues.
// Each constant selects a compile-time specialized variant of reflex_frame_warp:
//   0: FC_HAS_TRANSLATION (3D translation fixed-point solver + 3x3 bilateral gather)
//   1: FC_HAS_DEPTH       (depth texture reads / depth-dependent paths)
//   2: FC_HAS_FG_LOCK     (18x18 threadgroup SRAM foreground tile + barriers)
//   3: FC_HAS_MV          (motion-vector reads in foreground predicate)
//   4: FC_HAS_UI          (1:1 UI texture overlay / opaque early return)
//   5: FC_HAS_RETICLE     (reactive 144-300 Hz center reticle overlay)
constant bool FC_HAS_TRANSLATION [[function_constant(0)]];
constant bool FC_HAS_DEPTH [[function_constant(1)]];
constant bool FC_HAS_FG_LOCK [[function_constant(2)]];
constant bool FC_HAS_MV [[function_constant(3)]];
constant bool FC_HAS_UI [[function_constant(4)]];
constant bool FC_HAS_RETICLE [[function_constant(5)]];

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
    // v1.2: host-precomputed linear depth denominator c0 + c1*d and fn = f*n
    // (zero near/far clamping, range arithmetic or reversed-Z branches per pixel).
    float depth_c0;
    float depth_c1;
    float depth_fn;
    // v1.4: screen roll around +Z optical axis + reactive reticle overlay.
    float cos_roll;
    float sin_roll;
    float reticle_pulse;
    float reticle_radius_px;
    uint has_roll;
    uint _pad_v14[3];
};

static_assert(sizeof(ReflexWarpUniforms) == 160, "ReflexWarpUniforms size must match host");

// Convert NDC depth in [0,1] to positive view-space Z distance.
static inline float reflex_decode_depth(float d, constant ReflexWarpUniforms &u) {
    d = clamp(d, 0.0f, 1.0f);
    const float denom = max(u.depth_c0 + u.depth_c1 * d, 1e-6f);
    return u.depth_fn / denom;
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
    if (FC_HAS_MV && u.has_mv != 0u) {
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

// v1.4: Reactive center reticle overlay. Drawn at the very end of the warp
// right before color_out.write (never hidden by locked foreground, while opaque
// game UI still returns early and sits cleanly on top). The early bounding-box
// skip means ~99.92% of pixels execute only two float comparisons.
static inline half3 reflex_apply_reticle(
    half3 rgb,
    uint2 gid,
    constant ReflexWarpUniforms &u
) {
    const float dx = ((float)gid.x + 0.5f) - 0.5f * (float)u.width;
    const float dy = ((float)gid.y + 0.5f) - 0.5f * (float)u.height;
    if (fabs(dx) > 20.0f || fabs(dy) > 20.0f) return rgb;

    const float pulse = clamp(u.reticle_pulse, 0.0f, 1.0f);
    const float radius = (u.reticle_radius_px > 0.0f) ? u.reticle_radius_px : 6.0f;
    const float gap = fmax(2.5f, radius * (1.0f - 0.35f * pulse));
    const float tick_len = 5.0f;
    const float half_thick = 0.55f;
    const float ax = fabs(dx);
    const float ay = fabs(dy);

    // Crisp 1.5 px center dot + 4 short ticks with sub-pixel AA.
    const float dot_sdf = sqrt(dx * dx + dy * dy) - (0.75f + 0.15f * pulse);
    const float h_seg = fmax(gap - ax, ax - (gap + tick_len));
    const float v_seg = fmax(gap - ay, ay - (gap + tick_len));
    const float tick_sdf = min(fmax(h_seg, ay - half_thick),
                               fmax(v_seg, ax - half_thick));
    const float sdf = min(dot_sdf, tick_sdf);
    if (sdf > 1.5f) return rgb;

    const float fill = saturate(0.5f - sdf);
    const float outline = saturate(1.5f - sdf) * 0.5f;

    const float3 base_col = float3(0.95f, 0.98f, 1.0f);
    const float3 hot_col = float3(1.0f, 0.88f, 0.45f);
    const float3 reticle_col = mix(base_col, hot_col, pulse);
    float3 rgb_f = float3(rgb);
    rgb_f *= (1.0f - outline);
    rgb_f = mix(rgb_f, reticle_col, fill);
    return half3(rgb_f);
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
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);

    const float2 inv_size = 1.0f / float2((float)u.width, (float)u.height);
    const int2 ddims = int2((int)depth_in.get_width(), (int)depth_in.get_height());
    const float2 ddims_f = float2((float)ddims.x, (float)ddims.y);

    const float2 uv = (float2(gid) + 0.5f) * inv_size;
    const float inv_zoom = (u.inv_zoom > 0.5f && u.inv_zoom < 1.0f) ? u.inv_zoom : 1.0f;
    const float2 uv_zoomed = (uv - 0.5f) * inv_zoom + 0.5f;

    // v0.7/v0.8 foreground-anchored lock (3rd-person avatar / 1st-person viewmodel):
    // pixels closer than fg_lock_depth_m stay locked to their screen anchor while
    // camera reprojection never drags or shakes a centered foreground character.
    // v1.3: guarded by FC_HAS_FG_LOCK so variants without foreground lock strip
    // the 18x18 threadgroup SRAM tile, the atomic count and all barriers entirely.
    bool fg_blend_active = false;
    float fg_alpha = 0.0f;
    half3 fg_rgb = half3(0.0h);
    bool fg_interior = false;
    half3 fg_locked_rgb = half3(0.0h);
    const bool fg_lock_on = FC_HAS_FG_LOCK &&
                            (u.has_depth != 0u && u.fg_lock_depth_m > 0.0f);

    if (FC_HAS_FG_LOCK) {
        threadgroup uint8_t tg_fg[18][18];
        threadgroup atomic_uint tg_fg_count;
        if (fg_lock_on) {
            // v1.1: cooperative 18x18 threadgroup SRAM tile cache for the
            // foreground lock predicate. Every threadgroup loads its depth-space
            // bounding box once and shares whether any/all cells are locked. All
            // threads (including out-of-bounds threads of the final partial
            // 16x16 group) participate in the barriers below.
            const int2 tg_origin = int2(tgrid) * 16;
            const int2 tg_last = tg_origin + int2(15, 15);
            const float2 z_tg0 = ((float2(tg_origin) + 0.5f) * inv_size - 0.5f) * inv_zoom + 0.5f;
            const float2 z_tg1 = ((float2(tg_last) + 0.5f) * inv_size - 0.5f) * inv_zoom + 0.5f;
            const int2 d_min = clamp(int2(floor(z_tg0 * ddims_f)) - 1, int2(0), ddims - 1);
            const int2 d_max = clamp(int2(floor(z_tg1 * ddims_f)) + 1, int2(0), ddims - 1);
            const bool use_tg_fg = (d_max.x - d_min.x < 18) && (d_max.y - d_min.y < 18);
            int tile_count = 0;
            uint tile_fg_count = 0u;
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
            if (gid.x < u.width && gid.y < u.height) {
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
                    // Deep foreground interior: 100% screen-anchored at matching
                    // inv_zoom so foreground and background never exhibit a
                    // zoom-scale seam. Deferred until after UI opaque early-out.
                    fg_interior = true;
                    fg_locked_rgb = half3(color_in.sample(lin, uv_zoomed).rgb);
                } else if (fg_taps > 0) {
                    // Boundary pixel: average the locked foreground colors over
                    // the foreground taps in the 3x3 neighborhood. The foreground
                    // layer is screen-anchored, so this is the anti-aliased
                    // foreground coverage contribution mixed over the background.
                    half3 fg_sum = half3(0.0h);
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
                                fg_sum += half3(color_in.sample(lin, quv).rgb);
                            }
                        }
                    }
                    fg_rgb = fg_sum / half(fg_taps);
                    fg_blend_active = true;
                }
            }
        }
    }

    if (gid.x >= u.width || gid.y >= u.height) return;

    // v1.2: opaque UI (HUD / reticle / minimap) is composited 1:1 after the
    // warp, so write it immediately and skip 100% of ray rotation, depth solve,
    // translation fixed-point search and colour sampling. Semi-transparent UI
    // is fetched once here and kept in packed half registers for compositing.
    bool ui_semi = false;
    if (FC_HAS_UI && u.has_ui != 0u &&
        gid.x < ui_tex.get_width() && gid.y < ui_tex.get_height()) {
        const float4 ui = ui_tex.read(gid);
        if (ui.a >= 0.999999f) {
            color_out.write(float4(ui.rgb, 1.0f), gid);
            return;
        }
        ui_semi = (ui.a > 0.0f);
    }

    if (FC_HAS_FG_LOCK && fg_interior) {
        half3 locked_rgb = fg_locked_rgb;
        if (FC_HAS_UI && ui_semi) {
            const half4 ui = half4(ui_tex.read(gid));
            const half ui_a = ui.a;
            locked_rgb = half3(ui.rgb) * ui_a + locked_rgb * (1.0h - ui_a);
        }
        if (FC_HAS_RETICLE) {
            locked_rgb = reflex_apply_reticle(locked_rgb, gid, u);
        }
        color_out.write(float4(float3(locked_rgb), 1.0f), gid);
        return;
    }

    float2 ndc = uv * 2.0f - 1.0f; // [-1, 1], +x right, +y down

    // v0.6 dynamic overscan zoom: scale NDC rays slightly inward around optical
    // center so rotated rays remain strictly inside [0, 1]^2 (zero OOB streaks).
    ndc *= inv_zoom;

    // Ray in new camera space (+z forward). v1.4 screen roll around +Z rotates
    // the tangent-plane ray coordinates before pitch/yaw; zero cost when
    // has_roll == 0 (uniform branch).
    float2 rxy = float2(ndc.x * u.tan_half_fov_x, ndc.y * u.tan_half_fov_y);
    if (u.has_roll != 0u) {
        rxy = float2(u.cos_roll * rxy.x - u.sin_roll * rxy.y,
                     u.sin_roll * rxy.x + u.cos_roll * rxy.y);
    }
    float3 r = normalize(float3(rxy.x, rxy.y, 1.0f));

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
    // v1.2: cache the initial depth texel so the fixed-point solver can
    // early-exit when its refined UV lands on the same integer depth pixel
    // (skipping a redundant decode) and the downstream reference read can
    // reuse it when the resolved lookup stays on that pixel.
    int2 cached_px = int2(0);
    float cached_raw = 0.0f;
    if (FC_HAS_TRANSLATION && FC_HAS_DEPTH &&
        u.has_depth != 0u && u.has_translation != 0u) {
        const float3 T = float3(u.delta_pos_x, u.delta_pos_y, u.delta_pos_z);
        const float inv_dz = 1.0f / max(d.z, 1e-4f);

        // Initial surface estimate from the rotational projection.
        cached_px = clamp(
            int2(floor(old_uv * ddims_f)),
            int2(0, 0), ddims - 1);
        cached_raw = reflex_read_depth_px(depth_in, cached_px, ddims);
        const float z0 = reflex_decode_depth(cached_raw, u);
        float s = (z0 - T.z) * inv_dz;
        if (s > 0.0f) {
            // Two fixed-point refinements converge quickly for late-latch deltas.
            int2 prev_ppx = cached_px;
            bool solved = false;
            for (int iter = 0; iter < 2; ++iter) {
                const float3 p = T + s * d;
                if (p.z <= 1e-4f) break;
                const float inv_pz = 1.0f / p.z;
                const float2 puv = float2(
                    (p.x * inv_pz) * inv_tan_x,
                    (p.y * inv_pz) * inv_tan_y) * 0.5f + 0.5f;
                if (puv.x < -0.25f || puv.x > 1.25f || puv.y < -0.25f || puv.y > 1.25f) break;
                const int2 ppx = clamp(
                    int2(floor(puv * ddims_f)),
                    int2(0, 0), ddims - 1);
                // Same integer texel as the previous surface estimate: the
                // current s already matches that texel's Z, so puv is the
                // exact fixed point (skip decode and final reprojection).
                if (all(ppx == prev_ppx)) {
                    old_uv = puv;
                    depth_expected = p.z;
                    solved = true;
                    break;
                }
                prev_ppx = ppx;
                const float raw_p = reflex_read_depth_px(depth_in, ppx, ddims);
                // v1.2: identical raw depth means identical surface Z, so the
                // fixed-point solve has converged without another decode divide.
                if (raw_p == cached_raw) {
                    cached_px = ppx;
                    old_uv = puv;
                    depth_expected = p.z;
                    solved = true;
                    break;
                }
                const float z = reflex_decode_depth(raw_p, u);
                const float s_new = (z - T.z) * inv_dz;
                if (!(s_new > 0.0f)) break;
                s = s_new;
                cached_px = ppx;
                cached_raw = raw_p;
            }
            if (!solved) {
                const float3 p = T + s * d;
                if (p.z > 1e-4f) {
                    const float inv_pz = 1.0f / p.z;
                    old_uv = float2(
                        (p.x * inv_pz) * inv_tan_x,
                        (p.y * inv_pz) * inv_tan_y) * 0.5f + 0.5f;
                    depth_expected = p.z;
                }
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

    if (!FC_HAS_DEPTH || u.has_depth == 0u) {
        c = color_in.sample(lin, clamped);
    } else if (!FC_HAS_TRANSLATION || u.has_translation == 0u) {
        // v1.1 pure rotational warp fast path: the rotational projection is
        // exact and depth-independent, so no translation solver, depth-gradient
        // or parallax hypothesis search is needed. Only the locked-foreground
        // footprint guard requires a single raw-NDC depth test.
        bool bg_into_fg = false;
        if (FC_HAS_FG_LOCK && fg_lock_on && !oob) {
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
        const float raw_ref = all(cpx == cached_px)
            ? cached_raw
            : reflex_read_depth_px(depth_in, cpx, ddims);
        bool edge_discontinuity = false;

        // v1.2 3x3 depth gradient: gather raw-NDC min/max (4 cardinal taps
        // first, then diagonals) and compare the exact NDC-derived relative
        // span threshold without ever calling reflex_decode_depth. The
        // depth-consistency guard is also decoded-free via the linear
        // denominator: |fn - ze*den_ref| > 0.02*fn. Flat interiors therefore
        // skip every depth decode divide in the whole translation path.
        if (!oob) {
            float rmin = raw_ref;
            float rmax = raw_ref;
            const float rc = reflex_read_depth_px(depth_in, cpx + int2(1, 0), ddims);
            const float rl = reflex_read_depth_px(depth_in, cpx + int2(-1, 0), ddims);
            const float rd = reflex_read_depth_px(depth_in, cpx + int2(0, 1), ddims);
            const float ru = reflex_read_depth_px(depth_in, cpx + int2(0, -1), ddims);
            rmin = min(rmin, min(min(rc, rl), min(rd, ru)));
            rmax = max(rmax, max(max(rc, rl), max(rd, ru)));
            if (rmax - rmin > 1e-5f) {
                const float r_tr = reflex_read_depth_px(depth_in, cpx + int2(1, -1), ddims);
                const float r_tl = reflex_read_depth_px(depth_in, cpx + int2(-1, -1), ddims);
                const float r_br = reflex_read_depth_px(depth_in, cpx + int2(1, 1), ddims);
                const float r_bl = reflex_read_depth_px(depth_in, cpx + int2(-1, 1), ddims);
                rmin = min(rmin, min(min(r_tr, r_tl), min(r_br, r_bl)));
                rmax = max(rmax, max(max(r_tr, r_tl), max(r_br, r_bl)));
            }
            const float fn = u.depth_fn;
            const float cref = clamp(raw_ref, 0.0f, 1.0f);
            const float den_ref = max(u.depth_c0 + u.depth_c1 * cref, 1e-6f);
            if (rmax - rmin > 1e-5f) {
                // z = fn / denom, denom linear in raw NDC. Relative depth span
                // (zmax - zmin) / z_ref > 0.035 becomes the division-free
                // comparison (dhi - dlo) * den_ref > 0.035 * dlo * dhi.
                const float cmin = clamp(rmin, 0.0f, 1.0f);
                const float cmax = clamp(rmax, 0.0f, 1.0f);
                const float den_a = max(u.depth_c0 + u.depth_c1 * cmin, 1e-6f);
                const float den_b = max(u.depth_c0 + u.depth_c1 * cmax, 1e-6f);
                const float dlo = min(den_a, den_b);
                const float dhi = max(den_a, den_b);
                const float span_rhs = 0.035f * dlo * dhi;
                if (fn >= 1e-4f * den_ref) {
                    edge_discontinuity = ((dhi - dlo) * den_ref > span_rhs);
                } else {
                    edge_discontinuity = (fn * (dhi - dlo) > 1e-4f * span_rhs);
                }
            }
            if (depth_expected > 1e-4f) {
                const float zdiff_num = fabs(fn - depth_expected * den_ref);
                const bool depth_mismatch = (fn >= 1e-4f * den_ref)
                    ? (zdiff_num > 0.02f * fn)
                    : (zdiff_num > 0.02f * 1e-4f * den_ref);
                if (depth_mismatch) {
                    // Fixed-point solve landed in an occluded/disoccluded region:
                    // resolve the surface with the 3x3 hypothesis search below.
                    edge_discontinuity = true;
                }
            }
        }

        if (FC_HAS_FG_LOCK && fg_lock_on && !oob &&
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
            } else {
                z_ref = reflex_decode_depth(raw_ref, u);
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

    // v1.2: half-precision final colour blend & UI compositing.
    half3 rgb = half3(c.rgb);

    // v0.8 soft 2-pixel silhouette feathering on the foreground/background boundary.
    if (FC_HAS_FG_LOCK && fg_blend_active) {
        const half fg_a = half(fg_alpha);
        rgb = fg_rgb * fg_a + rgb * (1.0h - fg_a);
    }

    // Crisp HUD/reticle/minimap overlay: 1:1 screen-space composite AFTER the
    // warp (opaque pixels returned at the top; semi-transparent reused here).
    if (FC_HAS_UI && ui_semi) {
        const half4 ui = half4(ui_tex.read(gid));
        const half ui_a = ui.a;
        rgb = half3(ui.rgb) * ui_a + rgb * (1.0h - ui_a);
    }

    if (FC_HAS_RETICLE) {
        rgb = reflex_apply_reticle(rgb, gid, u);
    }

    color_out.write(float4(float3(rgb), 1.0f), gid);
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
#define REFLEX_MV_SIMD_GROUPS 18u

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
    float tan_half_fov_x;
    float tan_half_fov_y;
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

// v1.2: two-stage SIMD-group reduction. Stage 1 sums within each 32-lane
// SIMD group via simd_sum; lane 0 of each of the 18 groups stores one partial
// slot; after a single barrier thread 0 accumulates the 18 slots. One barrier
// per reduction instead of the previous 10-barrier scalar tree loop.
static inline float4 reflex_reduce_f4_tg(
    float4 v,
    uint tid,
    uint lane,
    uint sg,
    threadgroup float4 *slots
) {
    const float4 s = float4(
        simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
    if (lane == 0u) slots[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total = float4(0.0f);
    if (tid == 0u) {
        for (uint i = 0u; i < REFLEX_MV_SIMD_GROUPS; ++i) {
            total += slots[i];
        }
    }
    return total;
}

static inline float reflex_reduce_f1_tg(
    float v,
    uint tid,
    uint lane,
    uint sg,
    threadgroup float *slots
) {
    const float s = simd_sum(v);
    if (lane == 0u) slots[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (tid == 0u) {
        for (uint i = 0u; i < REFLEX_MV_SIMD_GROUPS; ++i) {
            total += slots[i];
        }
    }
    return total;
}

kernel void reflex_estimate_camera_mv(
    texture2d<float, access::read> mv_tex [[texture(0)]],
    texture2d<float, access::read> depth_tex [[texture(1)]],
    constant ReflexMvUniforms &u [[buffer(0)]],
    device ReflexMvResult *out [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]],
    uint lane_id [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float2 s_ang[REFLEX_MV_MAX_SAMPLES];
    // Nearness >= 0 for valid samples; negative marks an invalid sample.
    threadgroup float s_nearness[REFLEX_MV_MAX_SAMPLES];
    threadgroup float4 s_red[REFLEX_MV_SIMD_GROUPS];
    threadgroup float s_red1[REFLEX_MV_SIMD_GROUPS];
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
    // v1.2: zero all 18 SIMD-group reduction slots (keeps unused slots at zero
    // if a target GPU's simdgroup width exceeds 32).
    if (tid < REFLEX_MV_SIMD_GROUPS) {
        s_red[tid] = float4(0.0f);
        s_red1[tid] = 0.0f;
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
    // v1.2: host-precomputed tangents (zero per-thread tan()).
    const float tan_y = u.tan_half_fov_y;
    const float tan_x = u.tan_half_fov_x;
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
    const float4 red_v = base_valid
        ? float4(mv.x, mv.y, mv.x * mv.x, mv.y * mv.y)
        : float4(0.0f);
    const float red1_v = base_valid ? 1.0f : 0.0f;
    const float4 sums1 = reflex_reduce_f4_tg(
        red_v, tid, lane_id, simd_id, s_red);
    const float sumc1 = reflex_reduce_f1_tg(
        red1_v, tid, lane_id, simd_id, s_red1);

    if (tid == 0u) {
        const float4 sums = sums1;
        const uint base_count = (uint)round(sumc1);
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
    const float4 red_v2 = keep
        ? float4(mv.x, mv.y, ang.x, ang.y)
        : float4(0.0f);
    const float red1_v2 = keep ? 1.0f : 0.0f;
    const float4 sums2 = reflex_reduce_f4_tg(
        red_v2, tid, lane_id, simd_id, s_red);
    const float sumc2 = reflex_reduce_f1_tg(
        red1_v2, tid, lane_id, simd_id, s_red1);

    if (tid == 0u) {
        const float4 sums = sums2;
        const uint kept = (uint)round(sumc2);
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
