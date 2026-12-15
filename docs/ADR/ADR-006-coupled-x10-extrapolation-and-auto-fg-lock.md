# ADR-006: Coupled x10 Zero-Holdback Extrapolation Residual Warp, Auto Foreground-Lock Detection & Soft 2px Silhouette Feathering (`v0.8.0`)

- **Status:** Accepted (implemented in v0.8.0)
- **Date:** 2026-12-15

## Context

v0.7.0 anchored centered 3rd-person characters with `foreground_lock_depth_m` (0 character shake, 0 background leaks), but required the host to supply the depth cutoff manually and had a hard 1-pixel silhouette boundary. Separately, zero-holdback multi-frame extrapolation (`x2..x10` on a 30 FPS real cadence) predicts the next subframe from the previous real frame's observed camera velocity; it has zero distortion during steady turns, but a sudden stop, flick or reversal overshoots until the next real frame arrives (up to a full 33.3 ms real-frame period at x10).

## Decision

### 1. Coupled extrapolation residual warp (`metal_reflex_compute_extrap_residual_warp`)

- Added `MetalReflexExtrapWarpInput` and
  `bool metal_reflex_compute_extrap_residual_warp(MetalReflexContext *ctx, const MetalReflexExtrapWarpInput *input, MetalReflexWarpParams *out_params)`.
- Computes the exact residual between the live camera delta since real frame `N` and the zero-holdback prediction for extrapolation lead `alpha` (in real-frame periods, e.g. `k/10` for x10):
  `residual = live_delta_since_real_N - alpha * extrap_obs`.
- Explicit mode uses `delta_yaw_rad` / `delta_pitch_rad`. Context mode
  (`use_context_input = true`) integrates the calibrated timestamped live-input ring plus a new timestamped relative-pointer-delta ring over `[frame_render_time_s, present_time_s]`.
- Output is smoothly saturated with `tanh` at `+/- 2.0 deg`, translation residual is passed through, depth / foreground-lock fields are forwarded, and the exact minimum overscan zoom is produced via `metal_reflex_compute_required_overscan()`.
- During steady camera motion the residual is identically `0.00000 deg`; stops, flicks and reversals are corrected on the very next subframe (`3.333 ms` at x10).

### 2. Automatic central foreground character depth detection (`reflex_estimate_camera_mv`)

- Extended `ReflexMvResult` to 40 bytes (`center_nearness_p80`,
  `suggested_fg_lock_ndc`; `_Static_assert` kept aligned between Objective-C and MSL 3.2).
- The existing 32x18 MV estimator now samples the central 30% viewport window
  (`uv.x in [0.35, 0.65]`, `uv.y in [0.30, 0.85]`) into a threadgroup histogram (zero extra GPU pass, kernel remains `0.023 ms` median at 1080p).
- A foreground cluster is reported only when the central cluster median nearness is distinctly closer (higher nearness) than the overall scene median by `max(0.0015, 0.25 * scene_median)`, with at least 5 central samples and 5% of the central window. Uniform backgrounds / FPS views without a close occluder produce `0.0`.
- Suggested cutoff is ~`1.25 * char_z` (`0.8 * char_nearness` in clip-space nearness), converted to raw depth NDC for the configured depth encoding.
- Exposed `suggested_fg_lock_ndc` and `suggested_fg_lock_depth_m` in `MetalReflexStats`, plus `metal_reflex_get_suggested_fg_lock_depth(ctx, near_plane, far_plane, depth_reversed_z)` which decodes NDC to meters and clamps the cutoff to `[1.5 m, 8.0 m]`.

### 3. Soft 2-pixel silhouette feathering in `shaders/reflex_warp.metal`

- When `fg_lock_depth_m > 0` and depth is present, every pixel evaluates 3x3 depth coverage in the foreground-lock mask. Interior pixels with coverage `1.0` keep the bit-exact locked fast path.
- Boundary pixels (1-2 px foreground/background transition) blend a coverage-weighted average of locked foreground colors (`3x3` foreground taps) over the warped background with `fg_alpha = fg_taps / 9`. This anti-aliases the silhouette without 1-px staircase aliasing while keeping foreground interior mismatches at `0` and background color leaks at `0`.

### 4. Verification & benchmark expansion

- `tests/test_reflex_gpu.m` Test 14: coupled x10 (`30 -> 300 FPS`, `3.333 ms/subframe`) steady turn / sudden stop / hard reversal + context input-ring & relative-mouse modes, plus GPU residual warp with foreground character lock (interior mismatch check).
- Test 15: auto foreground-lock depth detection: Scene A (`z = 2.0 m` central character over `z = 20.0 m` background) cutoff in `[2.1 m, 3.5 m]`; Scene B (uniform `z = 20.0 m`) cutoff `0.0 m`.
- `tools/reflex_bench.m` banner updated to `v0.8` and new 30 FPS -> 300 FPS (`x10`) zero-holdback extrapolation + Reflex 1+2 end-to-end cadence section added.
- `docs/CHRONICLE.md` records the exact measured results.

## Verification (Apple M4 Max, 1080p, universal `x86_64 arm64`, `REFLEX_SHARED_GPU=1`)

- Build `-Wall -Wextra -Werror`: **0 warnings / 0 errors**; dylib architectures **`x86_64 arm64`**.
- **Test 13 (feathered foreground lock):** `fg_interior_mismatches = 0`, `fg_boundary_pixels = 1356`, `feathered = 1356`, `bg_char_leaks = 0`, `bg_PSNR = 46.97 dB`, GPU `0.147 ms`.
- **Test 14 (coupled x10):** `steady_residual = 0.00000 deg`, `stop_overshoot = 0.01275 deg`, `reversal_latency = 3.333 ms` (1 subframe), `max_rev_err = 0.02957 deg`, `ctx_ring_err = 0.00000 deg`, `ctx_mouse_err = 0.00000 deg`, GPU residual+fg lock `0.145 ms`, `interior_mismatches = 0/102896`, `bg_leaks = 0`, `bg_changed = 1623476`.
- **Test 15 (auto FG-lock):** Scene A `cutoff = 2.4985 m` (`suggested_ndc = 0.039062`, `depth_m = 2.4985`); Scene B `cutoff = 0.0000 m` (`suggested_ndc = 0.000000`, `depth_m = 0.0000`).
- **MV estimator @ 1080p:** GPU median `0.0233 ms` (`< 0.05 ms` target), yaw/pitch error `0.00%`.
- **`make bench` v0.8 x10 section:** `subframe_interval avg = 3.346 ms` (subframe `3.333 ms`), GPU/warp median `0.094 ms` (max `0.095 ms`), `steady_turn residual = 0.00000 deg`, `sudden_stop overshoot = 0.01275 deg`, `hard_reversal response = 3.333 ms`, `max_overscan = 1.0261x`.
