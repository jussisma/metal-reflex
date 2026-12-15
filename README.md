# metal-reflex v0.9.0 — Low-Latency Pacing & Late-Latch Camera Frame Warp for Apple Metal

Engine-agnostic, zero-dependency low-latency library for Apple Metal written in C11 / Objective-C / MSL 3.2. It ships as a universal binary (`arm64 + x86_64`) with the MSL 3.2 warp + camera-estimator shader embedded directly into `libmetal_reflex.dylib`, so it is safe to `dlopen` from native ARM64 renderers and Rosetta x86_64 bridges.

**v0.9.0 in one line:** Reflex 1 collapses input-to-photon latency to one frame, Reflex 2 warps the final frame with depth/UI/foreground protection, a GPU motion-vector estimator learns camera gain online and auto-detects a third-person character depth cutoff, and the coupled `x10` extrapolation residual warp turns 30 FPS real frames into 300 FPS zero-holdback presentation with zero steady-state distortion.

## Capabilities

1. **Reflex 1 — adaptive low-latency pacing**
   - `metal_reflex_sleep()` + `MTLSharedEvent` caps GPU queue depth to one in-flight frame.
   - Unified EMA + 32-frame rolling **p90** CPU/GPU estimators drive one late-latch sleep immediately before input sampling.
   - Runtime modes: `OFF`, `ON` (default), `ON_PLUS_BOOST` (burst-tightened dynamic margin), and `ULTRA_LOW_LATENCY` (forced 1-in-flight, 0.35 ms margin).
   - Optional unified `target_fps` cap; rolling 128-frame latency percentiles (`p50`/`p95`/`p99`/`min`) and stage breakdown stats.
2. **Reflex 2 — late-latch camera reprojection warp (MSL 3.2)**
   - Pure rotational warp (`metal_reflex_encode_frame_warp`), or depth-aware 3D rotational + translational warp (`metal_reflex_encode_frame_warp_ex` with `R32Float` depth, forward or reversed-Z).
   - Crisp 1:1 post-warp `ui_tex` overlay: opaque HUD/reticle/minimap pixels stay bit-exact.
   - Foreground-safe silhouettes: 3×3 depth-gradient detection, nearest-consistent depth-hypothesis resolution, bilateral colour gather, mirrored-repeat + soft-blur OOB fallback, and perspective-exact overscan zoom.
   - Third-person / viewmodel foreground lock (`foreground_lock_depth_m`) with soft 2-pixel silhouette feathering.
   - **v0.9 zero-readback automatic foreground lock:** set `auto_foreground_lock = true` with `depth_in != NULL` and the encoder decodes the latest GPU-estimated character cutoff using the frame's near/far/depth encoding.
3. **GPU motion-vector camera estimator + online calibration**
   - `reflex_estimate_camera_mv` samples a 32×18 grid from engine motion vectors in a single 576-thread threadgroup, rejects near foreground depths with a 256-bin threadgroup histogram, and returns FOV-exact trimmed-mean yaw/pitch plus an automatic central-character depth suggestion.
   - Non-blocking `metal_reflex_observe_mv_async()` + `metal_reflex_poll_observed_camera()` with an 8-slot shared readback ring.
   - `metal_reflex_feed_camera_observation()` learns signed camera gain with deadzone, coherence bounds, and innovation gating; `metal_reflex_compute_continuous_warp()` integrates calibrated live input for strictly monotonic warps across intermediate and real frames.
   - `metal_reflex_compute_lead_warp()` adds a complementary lead buffer for relative pointer input with steady overscan and zero-jitter return to rest.
4. **Coupled `x10` zero-holdback extrapolation residual warp**
   - `metal_reflex_compute_extrap_residual_warp()` computes `residual = live_delta_since_real_N - alpha * extrap_obs` for subframe `k/10`, using explicit deltas or the calibrated live-input and timestamped relative-pointer rings, with exact required overscan zoom.
   - Steady camera motion has zero distortion; sudden stops and reversals are corrected in one 3.333 ms subframe.

## Measured benchmarks — Apple M4 Max, 1080p

All numbers below come from a real `REFLEX_SHARED_GPU=1 make test` and `make bench` run on Apple M4 Max (headless, macOS). GPU times are `MTLCommandBuffer.GPUEndTime - GPUStartTime` medians/averages as reported by the tool.

### Reflex 1 — mode sweep (`make test`, 40 frames)

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) | ema GPU (ms) |
|---|---:|---:|---:|---:|---:|
| `OFF` | 6.731 | 6.755 | 6.790 | 2.724 | 2.249 |
| `ON` | 3.879 | 3.969 | 4.026 | 2.716 | 2.248 |
| `ON_PLUS_BOOST` | 2.750 | 2.798 | 2.858 | 2.704 | 2.247 |
| `ULTRA_LOW_LATENCY` | 2.719 | 2.742 | 2.764 | 2.700 | 2.252 |

`OFF → ON` saved **p50 2.851 ms / p95 2.786 ms / p99 2.764 ms**; `ON → BOOST` reduced p50 by **1.129 ms**; `ON → ULTRA` reduced p50 by **1.161 ms**. Pacing test: naive 3-queue **3.32 ms** → Reflex 1-in-flight **0.79 ms** (**2.53 ms saved, 76.2 %**).

### Reflex 2 — warp quality & cost (`make test`, 1080p)

| Check | GPU / result |
|---|---|
| Rotational warp | **0.059 ms** avg (max 0.060); PSNR **22.97 → 57.21 dB** (+34.24) |
| Depth+UI 3D warp | **0.189 ms**; world PSNR **56.72 dB** (+45.28 over 11.44 unwarped); opaque UI **110,304 px, 0 mismatches** |
| Foreground-protected warp | **0.093 ms**; 1,899,322 bg px, **27** silhouette tolerance leaks, fg interior **99.00 dB** |
| 3rd-person anchored + 2px feather | **0.150 ms**; **0** interior mismatches, **0** bg leaks, bg PSNR **46.99 dB**, 1356/1356 boundary px feathered |
| **v0.9 auto foreground-lock warp** | **0.238 ms**; auto cutoff **2.4985 m** from `2.0 m` character / `20.0 m` bg; **0/182,299** interior mismatches, **0** leaks, bg PSNR **57.57 dB** |
| MFG residual `t = 0.50` | **23.32 → 56.47 dB** (+33.15) |
| MV camera estimator | **0.0230 ms** median; yaw **2.500°** / pitch **-1.500°**, **0.00 %** error; async poll **0.00 %** |
| Online gain calibration (20 frames) | learned **-2.4010 / +1.6002** vs true `-2.40 / +1.60` (0.04 % / 0.01 %), confidence **0.946** |
| Continuous warp `t=0.25..1.0` | **0 backward steps**, **0.00000°** max jitter |
| MFG + Reflex 2 `x4` cadence (30→120 FPS) | real interval **33.90 ms** avg (target 33.33); 21 warps; **0** UI mismatches; GPU median **0.103–0.104 ms**; PSNR **54.93–55.48 dB** |
| Coupled `x10` test (30→300 FPS) | steady residual **0.00000°**; stop overshoot **0.01275°**; reversal **3.333 ms**; GPU residual + fg-lock **0.134 ms**; **0** interior mismatches / **0** leaks |

### Controlled `make bench` — 30 FPS and 60 FPS synthetic 1080p workloads

30 FPS (budget 33.33 ms; measured 33.29 ms GPU/frame; 377 warp passes; 24 frames):

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) |
|---|---:|---:|---:|---:|
| `OFF (3q)` | 100.373 | 100.949 | 100.949 | 34.056 |
| `ON` | 34.603 | 35.098 | 35.192 | 34.449 |
| `ON_PLUS_BOOST` | 35.063 | 35.333 | 35.755 | 34.531 |
| `ULTRA_LOW_LATENCY` | 34.689 | 35.146 | 35.182 | 34.580 |

60 FPS (budget 16.67 ms; measured 16.69 ms GPU/frame; 189 warp passes; 36 frames):

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) |
|---|---:|---:|---:|---:|
| `OFF (3q)` | 50.906 | 51.115 | 51.151 | 17.674 |
| `ON` | 17.734 | 19.075 | 19.568 | 17.649 |
| `ON_PLUS_BOOST` | 17.727 | 18.715 | 18.852 | 17.654 |
| `ULTRA_LOW_LATENCY` | 17.736 | 18.201 | 18.240 | 17.600 |

### Coupled `x10` 30 → 300 FPS zero-holdback extrapolation (`make bench`)

3 real frames, 27 extrapolated subframes at 3.333 ms/subframe:

| Metric | Result |
|---|---|
| Subframe interval avg (min / max) | **3.342 ms** (2.963 / 3.709 ms) |
| GPU per residual warp median (max) | **0.094 ms** (0.097 ms) |
| Steady-turn residual | **0.00000°** |
| Sudden-stop overshoot | **0.01275°** |
| Hard-reversal response | **3.333 ms** (one subframe) |
| Max overscan | **1.0261×** |
| Input-to-display slot vs 30 FPS holdback | **3.333 ms** vs **33.33 ms** |

## Quick start

```sh
make clean && REFLEX_SHARED_GPU=1 make test
make bench
lipo -info build/libmetal_reflex.dylib
```

The build embeds `shaders/reflex_warp.metal` into `build/reflex_shader_embed.h`, compiles the universal `arm64 + x86_64` dylib with `-Wall -Wextra -Werror`, and runs all 16 headless GPU tests. `make bench` runs the controlled 30/60 FPS pacing sweeps and the coupled `x10` extrapolation cadence.

## Minimal C integration

```c
#include "metal_reflex.h"
#include <string.h>

/* Per real frame: pace -> render -> auto-lock warp -> async MV observe. */
metal_reflex_sleep(ctx);
metal_reflex_mark_sim_start(ctx);
/* ... sample input, render real scene into color_in / depth_in / mv_tex / hud_tex ... */

/* Encode MV estimation into the same command buffer (non-blocking). */
metal_reflex_observe_mv_async(ctx, cb, mv_tex, depth_in, W, H,
                              1.0f / W, 1.0f / H, fov_y, aspect, reversed_z);

MetalReflexWarpParams wp;
memset(&wp, 0, sizeof(wp));
wp.width = W; wp.height = H;
wp.fov_y_rad = fov_y; wp.aspect = aspect;
wp.delta_yaw_rad = late_yaw; wp.delta_pitch_rad = late_pitch;
wp.depth_reversed_z = reversed_z; wp.near_plane = 0.1f; wp.far_plane = 100.0f;
wp.foreground_lock_depth_m = 0.0f;   /* automatic: no manual cutoff tuning */
wp.auto_foreground_lock = true;      /* v0.9 zero-readback character lock */
metal_reflex_encode_frame_warp_ex(ctx, cb, color_in, depth_in, hud_tex,
                                  color_out, &wp);
metal_reflex_mark_sim_end(ctx);
metal_reflex_attach_command_buffer(ctx, cb);
/* commit + present */

/* Between real frames: x10 subframes (alpha = k/10, k = 1..9). */
MetalReflexExtrapWarpInput xi;
memset(&xi, 0, sizeof(xi));
xi.width = W; xi.height = H; xi.fov_y_rad = fov_y; xi.aspect = aspect;
xi.alpha = 0.1f * k;
xi.extrap_obs_yaw_rad = last_real_obs_yaw;
xi.extrap_obs_pitch_rad = last_real_obs_pitch;
xi.has_depth = true; xi.depth_reversed_z = reversed_z;
xi.near_plane = 0.1f; xi.far_plane = 100.0f;
xi.use_context_input = true;         /* integrate calibrated input rings */
xi.frame_render_time_s = real_render_t;
xi.present_time_s = subframe_present_t;
MetalReflexWarpParams xwp;
metal_reflex_compute_extrap_residual_warp(ctx, &xi, &xwp);
xwp.auto_foreground_lock = true;
metal_reflex_encode_frame_warp_ex(ctx, sub_cb, sub_color, sub_depth, hud_tex,
                                  present_color, &xwp);
/* commit + present */
```

See [`docs/INTEGRATION.md`](docs/INTEGRATION.md) for the complete `dlopen`/direct-link, Objective-C, and Rust FFI integration flows.

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — pacing model, warp math, foreground lock, MV estimator, calibration, overscan, and coupled `x10` extrapolation.
- [ADR-001: p90 + EMA Low-Latency Pacing](docs/ADR/ADR-001-p90-low-latency-pacing.md)
- [ADR-002: Foreground-Safe 3D Frame Warp](docs/ADR/ADR-002-foreground-safe-3d-frame-warp.md)
- [ADR-003: Online Camera-Gain & Continuous Warp](docs/ADR/ADR-003-online-camera-gain-and-continuous-warp.md)
- [ADR-004: Lead-Buffer Zero-Jitter & Overscan Warp](docs/ADR/ADR-004-lead-buffer-zero-jitter-and-overscan-warp.md)
- [ADR-005: Third-Person Foreground-Anchored Warp](docs/ADR/ADR-005-third-person-foreground-anchored-warp.md)
- [ADR-006: Coupled x10 Extrapolation & Auto FG-Lock](docs/ADR/ADR-006-coupled-x10-extrapolation-and-auto-fg-lock.md)
- [Integration Guide](docs/INTEGRATION.md) — copy-pasteable C (`dlopen`), Objective-C, Rust FFI, and `libmetal_mfg` v0.9 pairing.
- [Engineering Chronicle](docs/CHRONICLE.md) — dated v0.1 → v0.9 history with real M4 Max GPU timings, PSNR, calibration accuracy, and benchmark tables.
