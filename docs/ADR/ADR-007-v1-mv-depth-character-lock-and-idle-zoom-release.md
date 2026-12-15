# ADR-007: MV+Depth Character-Only Foreground Lock, Temporal Auto-FG Smoothing & Idle Overscan Release (`v1.0.0`)

- **Status:** Accepted (implemented in v1.0.0)
- **Date:** 2026-12-16

## Context

Live third-person validation of v0.9.0 exposed three concrete issues:

1. **Continuous ground-plane tearing:** a pure depth-threshold lock (`z <= fg_lock_depth_m`) anchors not only the central third-person character (`z ≈ 2.4 m`), but also the near road/ground plane (`z = 1.8 m .. 4.5 m`) directly in front of the camera. When the background warps while the near road stays locked, painted lane lines are visibly sliced along the depth contour.
2. **Per-frame `auto_fg` oscillation:** the MV estimator's `suggested_fg_lock_ndc` bounced frame-to-frame (e.g. `3.55 m <-> 4.57 m`), making the depth contour flicker up and down the ground plane.
3. **Sticky overscan zoom at rest:** `metal_reflex_compute_lead_warp()` kept `current_overscan_zoom` elevated (~`1.0464×`) even when the camera was stationary, paying warp/zoom overhead at rest.

## Decision

### 1. Version 1.0.0 macros

Added clean version macros to [`include/metal_reflex.h`](../../include/metal_reflex.h):

```c
#define METAL_REFLEX_VERSION_MAJOR 1
#define METAL_REFLEX_VERSION_MINOR 0
#define METAL_REFLEX_VERSION_PATCH 0
#define METAL_REFLEX_VERSION_STRING "1.0.0"
```

All v0.1–v0.9 structs and functions remain layout/ABI-compatible; new fields are appended at the end of `MetalReflexWarpParams` and default to zero (`legacy depth-only behaviour`).

### 2. MV+Depth character-only foreground lock

- Appended optional fields to `MetalReflexWarpParams`:
  - `float mv_scale_x`, `float mv_scale_y` — raw motion-vector to normalized UV delta (same convention as `metal_reflex_observe_mv_async()`),
  - `float fg_static_mv_max_px` — static screen-space speed ceiling in pixels/frame. When `<= 0.0f`, the host derives `clamp(0.30 * expected_bg_mv_px, 2.5f, 12.0f)` from the requested/observed camera rotation.
- Added the ABI-safe extended encoder
  `bool metal_reflex_encode_frame_warp_mv(ctx, cb, color_in, depth_in, mv_in, ui_in, color_out, params)`.
  `metal_reflex_encode_frame_warp_ex()` now forwards directly with `mv_in = NULL`, eliminating code duplication and preserving all legacy callers.
- Extended `ReflexWarpUniforms` to 80 bytes (asserted in both Objective-C and MSL 3.2): added `has_mv`, `mv_scale_x`, `mv_scale_y`, `fg_static_mv_max_px`; the shader binds `mv_in` at texture index 4 with a 1×1 `RG32Float` dummy fallback.
- Added `reflex_is_fg_locked(q, ddims, depth_in, mv_in, u)` in `shaders/reflex_warp.metal`:
  - requires `zq <= fg_lock_depth_m`,
  - when `has_mv != 0`, samples `mv_in` nearest at `q` and requires
    `length(mv_uv * float2(width, height)) <= fg_static_mv_max_px`.
- The predicate drives all three foreground-lock paths: 3×3 coverage feathering, boundary colour gather, and background disocclusion recovery/rejection. A screen-anchored character (`z ≈ 2.4 m`, `|mv| = 0 px`) stays 100% locked, while near moving road/ground pixels (`|mv| ≈ 20+ px`) remain unlocked and warp continuously with the rest of the scene across the depth contour. Near moving road pixels are never falsely rejected as character leaks.

### 3. Temporal EMA smoothing of `auto_fg`

`reflex_apply_fg_suggestion_locked()` now applies an asymmetric temporal EMA:

- `0 -> first cluster`: immediate snap (preserves Test 15 Scene A detection),
- `valid -> valid`: `smoothed = prev + 0.18 * (raw - prev)` (removes frame-to-frame cutoff jitter),
- `valid -> empty scene`: immediate reset to `0` and `0.0 m` (preserves Test 15 Scene B `0.0` release).

The smoothed raw suggestion is stored alongside the encoded/clamped `suggested_fg_lock_ndc` so `metal_reflex_get_suggested_fg_lock_depth()` and the zero-readback encoder path consume the same stable cutoff.

### 4. Idle overscan release to `1.0000×`

In `metal_reflex_compute_lead_warp()`, when both filtered output yaw and pitch stay below `0.00015 rad` for at least `0.25 s`, the overscan envelope releases monotonically toward `1.0000f` at `0.25 / s` (`1.0464× -> 1.0000×` in about `0.18 s` once rest is detected). Active motion still attacks gently at `0.04 / s`, preserving the v0.6 zero-jolt control law; Test 12 remains green.

### 5. Test 17 — 3rd-person continuous sloped road + anchored character

Added `tests/test_reflex_gpu.m` Test 17 at `1920×1080`:

- Continuous sloped road plane (`y = a + b z`, `z = 1.8 m` at the bottom of frame to `30 m` at the horizon), textured dark asphalt, continuous bright white lane lines crossing `z = 4.0 m`, exact rotational motion vectors for `delta_yaw = 1.5°`.
- Central screen-anchored character rectangle at `z = 2.4 m` with `mv = (0, 0)`.
- Runs depth-only baseline (`mv_in = NULL`) and MV+Depth (`metal_reflex_encode_frame_warp_mv`) with `foreground_lock_depth_m = 4.0 m`.
- Asserts character interior mismatches `== 0`, road transition band (`z ∈ [2 m, 6 m]`, outside character and disocclusion margin) PSNR `>= 48 dB` against the analytically rotated ground plane, character-to-background leaks `== 0`, and GPU pass time `<= 0.35 ms`.
- Also checks idle overscan release: active calibrated motion raises peak overscan to `1.0464×`; after `1.0 s` of zero input `overscan_zoom <= 1.0005×` and monotonically non-increasing.

## Verification (Apple M4 Max, 1080p, universal `x86_64 arm64`, strict `make clean && make test && make bench`, no `REFLEX_SHARED_GPU`)

- Build `-Wall -Wextra -Werror`: **0 warnings / 0 errors**; dylib architectures **`x86_64 arm64`**.
- **17/17 GPU tests PASS.**
- **Test 17 (MV+Depth character-only lock @ 1080p):** GPU median **0.232 ms** (max 0.233 ms); depth-only road PSNR **20.93 dB** → MV+Depth road PSNR **58.26 dB** (`470,918` band pixels); character interior mismatches **0 / 134,848**; character-to-background leaks **0**.
- **Idle overscan release:** peak **1.0464×** → after `1.0 s` idle **1.0000×** (stats `1.0000×`, monotonic).
- **Regression checks:** Test 12 lead-buffer `max_backward_jump = 0.0390°`, onset `16.7 ms`, `rest_warp = 0.0000°`; Test 15 Scene A `2.4985 m` / Scene B `0.0000 m`; Test 16 `auto_cutoff = 2.4985 m`, `0 / 182,299` interior mismatches, `0` leaks, bg PSNR `57.57 dB`, GPU `0.207 ms`.
- **MV estimator:** GPU median **0.0223 ms**, yaw/pitch error **0.00%**.
- **`make bench` v1.0:** `depth+3D warp pass = 0.0819 ms`; x10 subframe interval avg **3.341 ms**, GPU/warp median **0.093 ms**, steady residual **0.00000°**, stop overshoot **0.01275°**, reversal **3.333 ms**, max overscan **1.0261×**.
