# ADR-004: Zero-Jitter Complementary Lead-Buffer Control Law & Perspective-Exact Overscan Warp

- **Status:** Accepted (implemented in v0.6.0)
- **Date:** 2026-12-15

## Context

Live 144 Hz testing of Reflex 2 late-latch frame warp paired with x4 multi-frame generation revealed two distinct failure modes in naive per-frame snapshot delta warping (`delta_yaw = gain * (M_live - M_frame_snap)`):

1. **Real-frame boundary sawtooth ("camera earthquake"):**
   - When real frame `N` finishes rendering, its interpolated sub-frames (`t = 0.25, 0.50, 0.75`) and real frame (`t = 1.0`) span `[θ(N-1), θ(N)]`.
   - Under a 2-frame game input-to-render pipeline delay, warping each frame by `gain * (M_live - M_frame_snap)` resets the warp delta to `~0` at the start of frame `N+1` while `interp(0.25)` is baked `0.75` frames behind `real(N+1)`.
   - The displayed camera angle snaps backward by up to **`1.53°`** (30–50 px at 1080p) at every real-frame boundary (`30–60 Hz` sawtooth oscillation).
   - Furthermore, committing all 4 sub-frames back-to-back into `CAMetalLayer` without just-in-time CPU pacing samples stale mouse coordinates for queued drawables and adds `+16..35 ms` of presentation queue latency.

2. **1-pixel stretched vertical border strips on out-of-bounds reprojection:**
   - Pure rotational warp projects boundary pixels outside `[0, 1]²` by `~(1 + tan²(fov_x/2)) * |delta_yaw| / tan(fov_x/2)` (roughly `3.5–4.5%` per side at `±2.0°` on a 16:9 `60°` vertical FOV viewport).
   - Clamping `old_uv` to `[0, 1]` before directional border sampling maps every out-of-bounds pixel in a row to the exact same `(0, old_uv.y)` or `(1, old_uv.y)` column, producing a flat horizontal streak across the newly exposed strip.

## Decision

### 1. Complementary Lead-Buffer Control Law (`metal_reflex_compute_lead_warp`)
Move live relative-delta ingestion, delay-aligned sign-locked calibration, and per-subframe lead-state tracking into `metal-reflex`:

- **Ingestion (`metal_reflex_record_relative_delta`):** High-frequency (up to 1000 Hz) raw pointer deltas accumulate atomically under the context lock.
- **Delay-aligned sign-locked calibration (`metal_reflex_on_real_frame_observed`):** Maintains a 4-frame history ring to align GPU MV-measured camera rotation (`reflex_estimate_camera_mv`) against the 2-frame-lagged steady-direction mouse delta (`dmx1, dmx2, dmx3` same sign), voting on sign and locking after 16 coherent samples so sign/gain never flips.
- **Per-subframe complementary update (`lead_axis_step`):**
  - Each sub-frame adds incremental live input impulse (`+gain * dm_step` for mouse and/or `+learned_gain * stick * dt` for gamepad) and subtracts `1 / sub_frames_per_real` of the newly observed real frame's realized rotation (`-obs / M`).
  - Because `Δbaked = +obs / M` and `Δlead = +gain * dm_step - obs / M`, the realized rotation cancels identically (`Δdisplayed = +gain * dm_step`), yielding strictly continuous sub-frame camera motion across real-frame boundaries even under 2-frame game lag and ±30% nonlinear sensitivity mismatch.
  - When input is idle (`|impulse| < 1e-7`), drain may only move `lead` toward `0` (never past `0` and never away from `0`), eliminating springback and guaranteeing `rest_warp == 0.0000°`.
  - Soft-clamped via `max_warp * tanh(lead / max_warp)` (`max_warp = 0.035 rad = ±2.0°`) with gentle exponential leak (`tau = 0.09s` idle / `0.25s` active) so windup is impossible.

### 2. Perspective-Exact Overscan Zoom + Mirrored-Blur Fallback (`shaders/reflex_warp.metal`)
- **Exact corner solver (`metal_reflex_compute_required_overscan`):** Binary-searches (14 iterations, ~30 ns CPU) the exact minimum uniform zoom factor (`inv_zoom = 1 / zoom`, packed into `ReflexWarpUniforms.inv_zoom` keeping the 64-byte uniform layout intact) guaranteeing all 4 perspective-rotated corners `(±tan_x, ±tan_y, 1)` project strictly inside `[0, 1]²`.
- **Fast-attack / slow-release envelope:** Inside `metal_reflex_compute_lead_warp`, overscan attacks immediately (zero stretched-border frames ever), holds for `1.2 s` during active aiming (eliminating zoom-breathing/pumping), and releases smoothly at `0.045/s` back to `1.000×` at rest.
- **Mirrored-repeat + 7-tap soft directional blur fallback:** For callers that disable overscan or exceed `max_overscan_zoom`, the shader replaces constant-column clamping with `address::mirrored_repeat` + OOB-distance-scaled blur and mild edge feathering, permanently eliminating 1-pixel horizontal streaks.

## Verification (Apple M4 Max, `-Wall -Wextra -Werror`)
- `make test` (all 12 GPU & control-law tests PASS):
  - `Reflex 2 Rotational Warp @ 1080p`: `0.044 ms` GPU, `57.21 dB` PSNR (`+34.24 dB`).
  - `v0.6 Overscan + Mirrored-Blur Edge Guard @ 2.2°`: `req_zoom = 1.0908×`, `overscan_hgrad = 0.166` (matches `src_hgrad = 0.165`), `mirrored_hgrad = 0.238` (zero flat 1-px streaks).
  - `v0.6 Lead-Buffer Zero-Jitter Control Law` (2-frame lag + nonlinear curve + start/steady/stop/reverse): `calib_err = 0.00%`, `locked = 1`, `max_backward_jump = 0.0758°` (20× lower than naive `1.533°`), `onset = 8.3 ms`, `max_overscan = 1.0666×`, `rest_warp = 0.0000°`.
- `make bench`: `30 FPS` `OFF 99.2 ms → ULTRA 34.4 ms`, `60 FPS` `OFF 50.4 ms → ULTRA 17.0 ms`.
