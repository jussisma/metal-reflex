# metal-reflex Architecture (v1.0.0)

`metal-reflex` is an engine-agnostic, zero-dependency low-latency library for Apple Metal. It is written in C11 / Objective-C / MSL 3.2 and ships as a universal macOS dynamic library (`arm64` + `x86_64`) with the MSL 3.2 warp and camera-estimator kernels embedded directly into the binary.

The library has two decoupled modules that can be used independently or together:

1. **Reflex 1 — low-latency frame pacing** (`metal_reflex_sleep`, `MTLSharedEvent`, adaptive CPU/GPU timing)
2. **Reflex 2 — late-latch camera reprojection warp** (`metal_reflex_encode_frame_warp`, `metal_reflex_encode_frame_warp_ex`, `metal_reflex_encode_frame_warp_mv`, MSL compute kernels)

Bridge helpers connect the modules to Multi-Frame Generation (`libmetal_mfg.dylib`): `metal_reflex_compute_mfg_residual_warp` for classic interpolation and `metal_reflex_compute_extrap_residual_warp` for coupled `x10` zero-holdback extrapolation.

v1.0.0 extends Reflex 2 with **MV+Depth character-only foreground lock** (`metal_reflex_encode_frame_warp_mv`), which combines the depth cutoff with screen-space motion vectors so only the screen-anchored character locks while near road/ground planes warp continuously with zero depth-contour tearing. It also adds temporal EMA smoothing for the automatic `auto_fg` suggestion, idle overscan release to `1.0000×`, and exposes `METAL_REFLEX_VERSION_MAJOR/MINOR/PATCH` and `METAL_REFLEX_VERSION_STRING` (`1.0.0`).

---

## 1. Public surface and lifecycle

Header: [`include/metal_reflex.h`](../include/metal_reflex.h)

```c
MetalReflexContext *metal_reflex_create(void *mtl_device, const MetalReflexConfig *config);
void metal_reflex_destroy(MetalReflexContext *ctx);
```

`mtl_device` is a borrowed `id<MTLDevice>` pointer. The context owns:

- one `MTLSharedEvent` used for GPU queue-depth tracking and timing callbacks,
- `MTLComputePipelineState` objects for `reflex_frame_warp` and `reflex_estimate_camera_mv` when `enable_frame_warp` is true,
- an 8-slot shared-memory MV result readback ring (`REFLEX_MV_RING`) for non-blocking async observations,
- 1×1 dummy depth/MV/UI textures used when optional textures are omitted,
- the camera-gain estimator, lead-buffer state, 512-entry timestamped live-input ring, timestamped relative-pointer ring, and automatic foreground-lock suggestion state,
- a `pthread_mutex_t` protecting all mutable state.

Configuration (`MetalReflexConfig`):

| Field | Default/normalisation | Meaning |
|---|---|---|
| `max_frames_in_flight` | `0` → `1` | Queue-depth cap enforced by the shared event. `1` is the low-latency setting. |
| `safety_margin_ms` | `<= 0` → `0.75` | Headroom kept before the predicted GPU-idle point. |
| `ema_alpha` | invalid → `0.25` | Smoothing factor for CPU/GPU EMA estimates. |
| `enable_frame_warp` | caller-provided | Compiles and retains the embedded MSL 3.2 compute pipelines. |
| `target_fps` | non-finite/negative → `0.0` | Optional frame-rate cap integrated into the same sleep deadline. |

The shader source is embedded at build time in `build/reflex_shader_embed.h` (`metal_reflex_warp_shader`). If the embedded symbol is unavailable, the loader falls back to `shaders/reflex_warp.metal`. Shader compilation uses `MTLLanguageVersion3_2`.

All functions are safe to call with `NULL` context (no-ops or `false`), and the context is internally mutex-protected. Callers must keep a context alive until in-flight command buffers have completed.

---

## 2. Reflex 1 — p90 + boost latency pacing

### 2.1 Timeline and queue-depth cap

Every command buffer handed to `metal_reflex_attach_command_buffer()` receives an incrementing `next_signal` value and an encoded `MTLSharedEvent` signal:

```text
next_signal += 1
[cb encodeSignalEvent:gpu_event value:next_signal]
[cb addCompletedHandler:...]
```

At the top of the next frame, `metal_reflex_sleep()` computes the event value that must already be signaled to keep at most `max_frames_in_flight` frames queued:

```text
wait_val = next_signal - max_frames_in_flight + 1   (when next_signal >= max_frames_in_flight)
```

With `max_frames_in_flight = 1`, frame *N+1* cannot start its CPU work until frame *N*'s command buffer has completed on the GPU. With `OFF`, up to three frames can be queued, adding whole-frame latency.

### 2.2 Adaptive late-latch sleep

The pacing decision is made once per frame immediately before input sampling:

1. **Estimates.** CPU simulation time is tracked from `metal_reflex_mark_sim_start()` → `metal_reflex_mark_sim_end()`. GPU time is read from `MTLCommandBuffer.GPUEndTime - GPUStartTime` in the completion handler. Both maintain an EMA and a 32-sample rolling **p90** window (`METAL_REFLEX_ROLLING_WINDOW`).
2. **Conservative inputs.** The sleep calculation uses `gpu_ms = max(ema_gpu_ms, p90_gpu_ms)` and `cpu_ms = max(ema_cpu_sim_ms, p90_cpu_sim_ms)`.
3. **GPU completion prediction.** `attach_command_buffer()` predicts when the submitted frame's GPU work will finish (`predicted_gpu_end_ns`). Partially overlapping frames are serialized after the predicted end of prior outstanding work, and the completion handler re-anchors the prediction from actual completion.
4. **Sleep deadline.** When GPU time exceeds CPU time plus the safety margin, the context sleeps for:

   ```text
   remaining_gpu = predicted_gpu_end - now
   sleep_target_ms = remaining_gpu - cpu_ms - margin
   ```

   Sleeps are only applied when the target is positive and below 50 ms. `sleep_ms_precise()` uses a coarse `nanosleep` for longer sleeps and `sched_yield()` spinning for the final sub-millisecond portion.
5. **Optional `target_fps` cap.** When `target_fps > 0`, a second deadline `last_frame_start + 1000/target_fps` is computed. The larger of the adaptive GPU-overlap sleep and the frame-pacing sleep is used.
6. **Hard cap.** After sleeping, the context spins until `gpu_event.signaledValue >= wait_val`, enforcing the in-flight limit regardless of sleep outcomes.

### 2.3 Modes

`MetalReflexMode` is selectable at runtime with `metal_reflex_set_mode()`; new contexts default to `ON`. Invalid enum values coerce to `ON`.

| Mode | Event cap | Adaptive sleep / `target_fps` | Safety margin |
|---|---|---|---|
| `METAL_REFLEX_MODE_OFF` | None (caller manages queue) | None — `metal_reflex_sleep()` returns immediately | N/A |
| `METAL_REFLEX_MODE_ON` | `config.max_frames_in_flight` | Enabled | `config.safety_margin_ms` |
| `METAL_REFLEX_MODE_ON_PLUS_BOOST` | `config.max_frames_in_flight` | Enabled | `margin * (0.45 - 0.35 * boost)` (minimum `0.02 ms`), `boost ∈ [0,1]` |
| `METAL_REFLEX_MODE_ULTRA_LOW_LATENCY` | Forced `1` regardless of config | Enabled, `max(EMA, p90)` | `0.35 * (1 - 0.25 * boost)`, floor `0.18 ms` |

In `ON_PLUS_BOOST`, rapid frame/input bursts raise `boost_level` by `0.35` (clamped to 1). A burst is detected when a frame interval is under 8 ms or under 65 % of the smoothed frame interval. The same detector runs in `metal_reflex_mark_sim_start()`. When cadence settles, boost decays (`×0.82` in `metal_reflex_sleep()`, `×0.85` in `metal_reflex_mark_sim_start()`) and snaps to zero below `0.001`. `ULTRA_LOW_LATENCY` uses the same detector to shrink its already tight 0.35 ms margin toward 0.18 ms and always caps the GPU queue at one frame in flight.

### 2.4 Statistics

`MetalReflexStats` exposes:

- EMA and p90 CPU sim / GPU time,
- `last_sleep_ms` and stage breakdown (`last_input_to_submit_ms`, `last_submit_to_gpu_done_ms`, `last_input_to_gpu_done_ms`),
- rolling input-to-photon latency percentiles over 128 frames: `p50_latency_ms`, `p95_latency_ms`, `p99_latency_ms`, `min_latency_ms`,
- counters `frames_paced`, `frames_warped`,
- camera-gain state (`learned_gain_yaw`, `learned_gain_pitch`, `camera_gain_confidence`),
- relative-pointer calibration (`mouse_rad_per_count_x/y`, `mouse_calib_samples`, `mouse_calib_locked`) and `current_overscan_zoom`,
- automatic foreground-lock suggestion (`suggested_fg_lock_ndc`, `suggested_fg_lock_depth_m`).

`metal_reflex_reset_latency_stats()` clears only the 128-frame latency window and leaves the EMA/p90 CPU/GPU estimators warm.

---

## 3. Reflex 2 — depth-aware 3D camera warp

### 3.1 Command encoding and parameters

`metal_reflex_encode_frame_warp()` is equivalent to `metal_reflex_encode_frame_warp_ex()` with `depth_in = NULL` and `ui_tex = NULL`. `metal_reflex_encode_frame_warp_ex()` forwards directly to `metal_reflex_encode_frame_warp_mv()` with `mv_in = NULL` (legacy depth-only behaviour, zero code duplication).

`_mv` (and the forwarding `_ex`) binds:

| Index | Texture | Format / use |
|---|---|---|
| 0 | `color_in` | Source frame, sampled with bilinear filtering |
| 1 | `color_out` | Destination frame, written 1:1 at output resolution |
| 2 | `depth_in` or 1×1 dummy | `R32Float` NDC depth of source frame |
| 3 | `ui_in` or 1×1 dummy | Screen-space HUD overlay |
| 4 | `mv_in` or 1×1 dummy | `RG32Float`/`RG16Float` motion vectors (nearest sample) |

`ReflexWarpUniforms` is exactly 80 bytes (`_Static_assert` in `src/metal_reflex.m`; `static_assert` in `shaders/reflex_warp.metal`): `width`, `height`, `delta_yaw_rad`, `delta_pitch_rad`, `tan_half_fov_x/y`, `delta_pos_xyz`, `near_plane`, `far_plane`, `depth_reversed_z`, `has_depth`, `has_ui`, `inv_zoom`, `fg_lock_depth_m`, and the v1.0 fields `has_mv`, `mv_scale_x`, `mv_scale_y`, `fg_static_mv_max_px`.

The dispatcher uses a 16×16 thread group over the output resolution. `depth_in` is treated as valid only when non-`NULL`, `near_plane`/`far_plane` are finite, `near_plane > 0`, and `far_plane > near_plane`. Otherwise the shader falls back to a pure rotational warp. `mv_in` is enabled only when non-`NULL` with finite `mv_scale_x/y`; otherwise `has_mv = 0` and the 1×1 dummy MV texture is bound.

`MetalReflexWarpParams` carries the late-latch camera delta, optional translation, depth encoding/planes, overscan controls, `foreground_lock_depth_m`, the v0.9 `bool auto_foreground_lock` flag, and the v1.0 MV+Depth fields `mv_scale_x`, `mv_scale_y`, `fg_static_mv_max_px` appended at the end (zero-initialisation preserves legacy behaviour). When `fg_static_mv_max_px <= 0`, the host derives `clamp(0.30 * expected_bg_mv_px, 2.5f, 12.0f)` from the requested/observed camera rotation (`expected_bg_mv_px` combines `|yaw| * W / (2 tan_half_fov_x)` and `|pitch| * H / (2 tan_half_fov_y)`).

### 3.2 Camera convention and backward mapping

Source (old) camera is at the origin looking `+Z`, `+x` right, `+y` down. The late camera pose is related by:

```text
p_old = R_y(delta_yaw) * R_x(delta_pitch) * p_new + delta_pos
```

For each output pixel `gid`:

1. Build normalized new-camera ray `r` from NDC and FOV.
2. Rotate into old-camera space: `d = R_y(delta_yaw) * R_x(delta_pitch) * r`.
3. Pure rotational lookup: project `d` to `old_uv`.
4. With depth: decode source NDC depth to positive view-space `Z` (reversed-Z and forward-Z supported), estimate scale `s = (z0 - T.z) / d.z`, then run two fixed-point refinements (`p = T + s*d`, project, decode depth, update `s`). The converged `p` gives `old_uv` and `depth_expected = p.z`.

### 3.3 Foreground-protected silhouette handling

1. **3×3 depth-gradient silhouette detector** around `old_uv`; relative span `(zmax - zmin) / z_ref > 0.035` marks a discontinuity, as does a depth mismatch above 2 % of `z_ref` between `z_ref` and `depth_expected`.
2. **Nearest-consistent 3×3 depth-hypothesis resolution** projects each depth candidate, validates it against the source depth buffer within 2 %, and picks the nearest consistent surface along the new view ray.
3. **Bilateral colour gather** weights the 3×3 neighborhood by spatial factors (center 1.0, axis 0.6, diagonal 0.35) and depth similarity `saturate(1 - rel_depth / 0.06)`.

### 3.4 Overscan and out-of-bounds fallback

`metal_reflex_compute_required_overscan()` finds the minimum uniform zoom (`<= 1.25×`) that keeps all four rotated perspective corners inside `[0, 1]²`. The shader multiplies NDC rays by `inv_zoom`. Any residual out-of-bounds strip uses `address::mirrored_repeat` with a 7-tap OOB-distance-scaled soft directional blur and subtle vignette feathering, avoiding flat 1-pixel border streaks. v0.9 accumulates this fallback in `half3` intermediates to reduce non-boundary color math cost.

### 3.5 Bit-exact HUD composition

The HUD overlay is read in screen space **after** the world warp at output pixel coordinates (`ui_tex.read(gid)`):

- `ui.a >= 0.999999f`: writes `float4(ui.rgb, 1.0f)` and returns immediately, preserving opaque HUD/reticle/minimap pixels bit-exactly,
- `0 < ui.a < 1`: composites with a blended `half3` intermediate,
- `ui.a == 0`: writes the warped world unchanged.

Output alpha is always `1.0`.

### 3.6 Foreground lock and soft silhouette feathering (v0.7 / v0.8 / v0.9 / v1.0)

When depth is available and `fg_lock_depth_m > 0`, pixels qualifying as foreground are protected:

- `reflex_is_fg_locked(q, ddims, depth_in, mv_in, u)` first requires decoded `view_z <= fg_lock_depth_m`. When `has_mv != 0`, it also samples `mv_in` nearest at `q` and requires `length(mv_uv * float2(width, height)) <= fg_static_mv_max_px`.
- The shader computes 3×3 foreground coverage `fg_alpha = fg_taps / 9` over the predicate.
- Deep interior pixels (`fg_alpha >= 0.99999`) take the bit-exact screen-anchored fast path (no camera shake).
- 1–2 px boundary pixels blend a coverage-weighted foreground colour over the warped background.
- Background rays landing in the locked foreground footprint never copy character pixels; they step along the warp displacement to recover adjacent unoccluded background, rejecting only candidates that satisfy the full depth+MV predicate.

**v0.9 automatic lock:** when `auto_foreground_lock == true`, `foreground_lock_depth_m <= 0`, and `depth_in != NULL`, the encoder reads the latest GPU-estimated `ctx->suggested_fg_lock_ndc` and decodes it with the current frame's `near_plane`, `far_plane`, and `depth_reversed_z`, clamping the resulting cutoff to `[1.5 m, 8.0 m]`.

**v1.0 MV+Depth character-only lock:** the near ground/road plane (`z = 1.8–4.5 m`) has large screen-space camera-parallax motion vectors (`|mv| ≈ 15–50 px`) while a screen-anchored third-person character (`z ≈ 2.4 m`) has near-zero motion (`|mv| ≈ 0–2 px`). Requiring both depth and static MV means the anchored character locks 100% while the near road stays unlocked and warps continuously with the background across `z = fg_lock_depth_m` — zero tearing, and moving near-road pixels are never falsely rejected as character leaks during background recovery. With `mv_in = NULL` (`has_mv = 0`), the original depth-only v0.7–v0.9 behaviour is preserved exactly.

---

## 4. Multi-Frame Generation residual warp

An MFG-generated frame interpolated at factor `t` already contains `t` of the camera motion since the last real frame, so the remaining motion is `residual = (1 - t) * delta_since_last_real_frame`.

`metal_reflex_compute_mfg_residual_warp()` validates input, clamps `t` to `[0, 1]`, optionally derives yaw/pitch from angular velocity over `time_since_last_real_frame_s`, scales yaw/pitch/translation by `1 - t`, and forwards depth mode and planes. The resulting `MetalReflexWarpParams` is passed directly to `metal_reflex_encode_frame_warp_ex()` for each generated frame before present.

---

## 5. GPU MV camera-motion estimator and online calibration

### 5.1 Motion-vector camera estimator

`reflex_estimate_camera_mv` dispatches one 576-thread threadgroup over a fixed **32 × 18** grid from the engine's motion-vector texture (texture 0: `RG32Float`/`RG16Float`, `xy = previous_uv - current_uv`, scaled to UV by `mv_scale_x/y`). Optional `R32Float` depth (texture 1) enables foreground rejection:

1. Each thread samples its cell's MV and depth and computes the exact per-sample camera rotation from the current screen ray to the old ray. `nearness = d` for reversed-Z, `1 - d` for forward-Z. A 256-bin threadgroup histogram produces the scene median; samples with `nearness > median + max(0.25 * |median|, 0.0015)` are rejected.
2. Depth-filtered samples undergo parallel tree reductions for mean/variance of `(du, dv)`. A second pass keeps samples within `2.5σ` per axis and reduces trimmed sums of `(du, dv, yaw, pitch)`.
3. In parallel, the kernel builds a second 256-bin nearness histogram over the central 30 % window (`uv.x ∈ [0.35, 0.65]`, `uv.y ∈ [0.30, 0.85]`). If a distinct near cluster exists, it emits `suggested_fg_lock_ndc` at roughly `0.8 ×` the character nearness (about `1.25 ×` character view depth), encoded in the configured depth convention.
4. Output `ReflexMvResult` is 40 bytes: `mean_du`, `mean_dv`, `mean_yaw_rad`, `mean_pitch_rad`, `valid_fraction`, `valid_count`, `total_count`, `center_nearness_p80`, `suggested_fg_lock_ndc`, `pad0`. Uniforms (`ReflexMvUniforms`, 48 bytes) and result layout are asserted against MSL with `_Static_assert`.

API:

- `metal_reflex_measure_camera_from_mv()` — synchronous helper: encodes, commits and waits on the supplied command buffer, returns measured yaw/pitch and publishes the foreground-lock suggestion.
- `metal_reflex_observe_mv_async()` — encodes into the caller's command buffer using the 8-slot shared-memory readback ring and returns immediately. The completion handler stores the measured pose and foreground suggestion and bumps `observed_generation`.
- `metal_reflex_poll_observed_camera()` — non-blocking poll returning the latest completed observation once.
- `metal_reflex_get_suggested_fg_lock_depth(ctx, near_plane, far_plane, depth_reversed_z)` — decodes the latest suggestion into view-space meters, clamped to `[1.5, 8.0]`; returns `0.0f` when no central foreground cluster exists.

**v1.0 temporal EMA smoothing of `auto_fg`:** `reflex_apply_fg_suggestion_locked()` smooths the suggestion asymmetrically: `0 -> first cluster` snaps immediately (instant Scene A detection), `valid -> valid` uses `alpha = 0.18` (removes frame-to-frame cutoff jitter), and `valid -> empty scene` resets immediately to `0` / `0.0 m` (instant Scene B release). The smoothed suggestion feeds both the zero-readback encoder path and `metal_reflex_get_suggested_fg_lock_depth()`.

### 5.2 Online camera-gain auto-calibration

`metal_reflex_feed_camera_observation()` learns signed `gain_yaw` / `gain_pitch` (rad/s per unit input) per axis:

- skips `|input| <= 0.08` (deadzone),
- rejects measured angular velocities outside `[0.05, 20] rad/s` (zero-rotation menus, camera-cut spikes),
- once seeded, rejects innovations beyond `max(0.6 * |learned_gain|, 0.75 rad/s)`,
- seeds on the first accepted observation and updates with damped EMA (`alpha = 0.25`),
- `camera_gain_confidence` starts at 0 and rises via `conf += 0.15 * (1 - conf)` per coherent frame, gating warps to exact zero before calibration.

### 5.3 Continuous late-latch warp

`metal_reflex_record_live_input(ctx, input_x, input_y, now_s)` pushes timestamped samples into a 512-entry ring. `metal_reflex_compute_continuous_warp(ctx, frame_render_time_s, present_time_s, width, height, fov_y_rad, aspect, out_params)` integrates the piecewise-constant ring input over `[render, present]`, multiplies by `camera_gain_confidence`, and applies smooth monotonic saturation `conf * 3.5° * tanh(raw / 3.5°)`. The same call supplies intermediate and real frames with strictly monotonic angle and zero step discontinuities.

### 5.4 Complementary lead-buffer warp (v0.6)

For relative pointer input, `metal_reflex_record_relative_delta()` ingests high-frequency deltas, `metal_reflex_on_real_frame_observed()` runs a delay-aligned sign-locked mouse calibration and arms the per-subframe realized-rotation drain, and `metal_reflex_compute_lead_warp()` updates the complementary lead state (`+gain * dm - observed / M`) with fast-attack / slow-release overscan slewing. The output is bounded to `±1.25°` with smooth return to exact `0.0000°` at rest.

**v1.0 idle overscan release:** when both filtered output yaw and pitch remain below `0.00015 rad` for at least `0.25 s`, the overscan envelope slews monotonically down at `0.25 / s` to exact `1.0000×` (`1.0464× -> 1.0000×` in about `0.18 s` once rest is detected), so stationary gameplay pays zero zoom and zero warp overhead. Active attack remains gentle (`0.04 / s`) to preserve the v0.6 zero-jolt control law.

---

## 6. Coupled x10 zero-holdback extrapolation (v0.8)

`metal_reflex_compute_extrap_residual_warp(ctx, input, out_params)` computes the exact correction for an extrapolated subframe shown at lead `alpha` (e.g. `k/10` for `x10`):

```text
residual = live_delta_since_real_N - alpha * extrap_obs
```

- Live delta comes from explicit yaw/pitch fields, or when `use_context_input == true` from the calibrated live-input ring plus the timestamped relative-pointer ring over `[frame_render_time_s, present_time_s]`.
- Residual yaw/pitch are softly bounded with `tanh` at `±2.0°`; translation residual is `delta_pos - alpha * extrap_obs_pos`.
- Depth encoding, near/far planes and optional `foreground_lock_depth_m` are forwarded.
- Exact required overscan zoom for the corrected rotation is computed via `metal_reflex_compute_required_overscan()`.

In steady camera motion `residual == 0` (no unnecessary distortion); sudden stops and reversals are corrected in one subframe. Setting `auto_foreground_lock = true` on the resulting `MetalReflexWarpParams` automatically anchors a third-person character during extrapolated frames as well; callers using `metal_reflex_encode_frame_warp_mv()` can also set `mv_scale_x/y` and `fg_static_mv_max_px` on the output params for character-only MV+Depth locking on extrapolated subframes.

---

## 7. Integration boundaries and performance notes

- **Universal binary:** `build/libmetal_reflex.dylib` contains `x86_64` and `arm64` slices, safe to `dlopen` from native ARM64 applications and Rosetta x86_64 bridges.
- **Public API is C ABI only:** no Objective-C headers are exposed to callers; Metal objects are passed as opaque `void *`.
- **Threading:** each context serialises state with a mutex; call `metal_reflex_sleep` from the render thread and encode frame warps in command-buffer submission order.
- **Cost at 1080p (M4 Max):** rotational warp ~0.06 ms, depth+UI 3D warp ~0.19 ms, foreground-protected warp ~0.09 ms, v0.9 auto foreground-lock warp **0.207 ms**, v1.0 MV+Depth character-only lock **0.232 ms** median (max 0.233 ms), MV estimator **0.0223 ms**, coupled `x10` residual warp **0.093 ms**. Exact dated runs are in `docs/CHRONICLE.md`.
- **Test 17 quality @ 1080p:** depth-only road-transition PSNR **20.93 dB** → MV+Depth **58.26 dB** across `470,918` transition-band pixels (`z ∈ [2, 6] m`), character interior mismatches **0 / 134,848**, character-to-background leaks **0**; idle overscan **1.0464× → 1.0000×** after `1.0 s` zero input.
- **Failure modes:** `metal_reflex_create` returns `NULL` if the device is missing, shader compilation fails, either pipeline fails, the MV readback ring cannot be allocated, or dummy textures cannot be allocated. Parameter helpers return `false` for invalid dimensions/FOV/aspect/depth planes/non-finite inputs. `metal_reflex_observe_mv_async` returns `false` when all 8 ring slots are still pending.

See also:

- [`ADR-001-p90-low-latency-pacing.md`](ADR/ADR-001-p90-low-latency-pacing.md)
- [`ADR-002-foreground-safe-3d-frame-warp.md`](ADR/ADR-002-foreground-safe-3d-frame-warp.md)
- [`ADR-003-online-camera-gain-and-continuous-warp.md`](ADR/ADR-003-online-camera-gain-and-continuous-warp.md)
- [`ADR-004-lead-buffer-zero-jitter-and-overscan-warp.md`](ADR/ADR-004-lead-buffer-zero-jitter-and-overscan-warp.md)
- [`ADR-005-third-person-foreground-anchored-warp.md`](ADR/ADR-005-third-person-foreground-anchored-warp.md)
- [`ADR-006-coupled-x10-extrapolation-and-auto-fg-lock.md`](ADR/ADR-006-coupled-x10-extrapolation-and-auto-fg-lock.md)
- [`ADR-007-v1-mv-depth-character-lock-and-idle-zoom-release.md`](ADR/ADR-007-v1-mv-depth-character-lock-and-idle-zoom-release.md)
- [`INTEGRATION.md`](INTEGRATION.md)
- [`CHRONICLE.md`](CHRONICLE.md)
