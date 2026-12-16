# metal-reflex v1.4.0 — Low-Latency Pacing, Late-Latch Camera/Action Frame Warp & Reactive Reticle for Apple Metal

Engine-agnostic, zero-dependency low-latency library for Apple Metal written in C11 / Objective-C / MSL 3.2. It ships as a universal binary (`arm64 + x86_64`) with the MSL 3.2 warp + camera-estimator shader embedded directly into `libmetal_reflex.dylib`, so it is safe to `dlopen` from native ARM64 renderers and Rosetta x86_64 bridges.

**v1.4.0 in one line:** Reflex 1 collapses input-to-photon latency to one frame with optional input-read late-latching (`metal_reflex_mark_input_read`), Reflex 2 compiles 6-bit dead-code-eliminated `MTLFunctionConstantValues` PSO variants (`0.0630 ms` 3D depth warp, **`0.019 ms` median per `x10` residual warp**), **Action-Warp** gives `< 3 ms` visual confirmation for steering/strafe onsets and aim/trigger recoil (`0/134,848` foreground mismatches, zero permanent tilt) plus an optional **`144–300 Hz` GPU reactive center reticle (`FC_HAS_RETICLE`)**, online **nonlinear gamepad stick calibration (`deadzone + gamma`)** achieves **`0.00%` fine-aim velocity error**, and the **MV+Depth character/vehicle-only foreground lock** keeps near road and oncoming traffic warping continuously (`57.69–58.33 dB`, zero mismatches/leaks).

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
   - **v1.0 MV+Depth character-only foreground lock:** `metal_reflex_encode_frame_warp_mv()` combines the depth cutoff with screen-space motion vectors so only static near pixels (the anchored character) lock; moving near road/ground pixels warp continuously with the background (`58.26 dB` road-transition PSNR vs `20.93 dB` depth-only, zero character mismatches/leaks).
   - **v1.0 temporal smoothing & idle release:** asymmetric EMA (`alpha = 0.18`, immediate snap from zero, immediate reset on empty scenes) stabilizes `auto_fg`; `metal_reflex_compute_lead_warp()` releases overscan smoothly back to `1.0000×` after `0.25 s` at rest.
3. **GPU motion-vector camera estimator + online calibration**
   - `reflex_estimate_camera_mv` samples a 32×18 grid from engine motion vectors in a single 576-thread threadgroup, rejects near foreground depths with a 256-bin threadgroup histogram, and returns FOV-exact trimmed-mean yaw/pitch plus an automatic central-character depth suggestion.
   - Non-blocking `metal_reflex_observe_mv_async()` + `metal_reflex_poll_observed_camera()` with an 8-slot shared readback ring.
   - `metal_reflex_feed_camera_observation()` learns signed camera gain with deadzone, coherence bounds, and innovation gating; `metal_reflex_compute_continuous_warp()` integrates calibrated live input for strictly monotonic warps across intermediate and real frames.
   - `metal_reflex_compute_lead_warp()` adds a complementary lead buffer for relative pointer input with steady overscan and zero-jitter return to rest.
4. **Coupled `x10` zero-holdback extrapolation residual warp**
   - `metal_reflex_compute_extrap_residual_warp()` computes `residual = live_delta_since_real_N - alpha * extrap_obs` for subframe `k/10`, using explicit deltas or the calibrated live-input and timestamped relative-pointer rings, with exact required overscan zoom.
   - Steady camera motion has zero distortion; sudden stops and reversals are corrected in one 3.333 ms subframe.

## Measured benchmarks — Apple M4 Max, 1080p

All numbers below come from the strict `make clean && make test && make bench` v1.4.0 run on Apple M4 Max (headless, macOS, **21/21 PASS**). GPU times are `MTLCommandBuffer.GPUEndTime - GPUStartTime` medians/averages as reported by the tool.

### Reflex 1 — mode sweep (`make test`, 40 frames)

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) | ema GPU (ms) |
|---|---:|---:|---:|---:|---:|
| `OFF` | 6.589 | 7.030 | 7.071 | 2.858 | 2.205 |
| `ON` | 3.906 | 4.078 | 4.177 | 2.876 | 2.222 |
| `ON_PLUS_BOOST` | 2.954 | 3.125 | 3.185 | 2.774 | 2.287 |
| `ULTRA_LOW_LATENCY` | 2.808 | 2.899 | 3.246 | 2.749 | 2.228 |

`OFF → ON` saved **p50 2.683 ms / p95 2.952 ms / p99 2.894 ms**; `ON → BOOST` reduced p50 by **0.952 ms**; `ON → ULTRA` reduced p50 by **1.097 ms**. Pacing test: naive 3-queue **3.53 ms** → Reflex 1-in-flight **1.10 ms** (**2.43 ms saved, 68.7 %**).

### Reflex 2 — warp quality & cost (`make test`, 1080p)

| Check | GPU / result |
|---|---|
| Rotational warp | **0.059 ms** avg (max 0.060); PSNR **22.97 → 57.21 dB** (+34.24) |
| Depth+UI 3D warp | **0.129 ms** (`v1.1: 0.190 ms`, **−32 %**); world PSNR **56.73 dB** (+45.29 over 11.44 unwarped); opaque UI **110,304 px, 0 mismatches** |
| Foreground-protected warp | **0.092 ms**; 1,899,322 bg px, **27** silhouette tolerance leaks, fg interior **99.00 dB** |
| 3rd-person anchored + 2px feather | **0.104 ms** (`v1.0: 0.243 ms`); **0** interior mismatches, **0** bg leaks, bg PSNR **46.99 dB**, 1356/1356 boundary px feathered |
| v0.9 auto foreground-lock warp | **0.099 ms** (`v1.0: 0.207 ms`); auto cutoff **2.4985 m** from `2.0 m` character / `20.0 m` bg; **0/182,299** interior mismatches, **0** leaks, bg PSNR **57.57 dB** |
| **v1.0/v1.1 MV+Depth character-only lock (sloped road)** | **0.096 ms** median (max `0.097`, **2.4×–4.5× faster**); depth-only road PSNR **20.93 dB** → MV+Depth **58.33 dB**; char interior **0/134,848** mismatches; **0** leaks; `470,918` transition-band pixels |
| **v1.2 MV+Depth driving scene (car + sloped road + oncoming traffic)** | **0.097 ms** median (max `0.099`); depth-only near PSNR **14.53 dB** → MV+Depth **57.69 dB** (**+43.16 dB**); player car **0/174,265** mismatches; **0** leaks |
| **v1.0 idle overscan release** | peak **1.0464×** → after `1.0 s` zero input **1.0000×** (stats `1.0000×`, monotonic) |
| MFG residual `t = 0.50` | **23.32 → 56.47 dB** (+33.15) |
| MV camera estimator (v1.2 SIMD) | **0.0175 ms** median (`v1.1: 0.0225 ms`, **−22 %**); yaw **2.500°** / pitch **-1.500°**, **0.00 %** error; async poll **0.00 %** |
| Online gain calibration (20 frames) | learned **-2.4010 / +1.6002** vs true `-2.40 / +1.60` (0.04 % / 0.01 %), confidence **0.946** |
| **v1.3 Nonlinear stick curve (24 frames)** | learned **`gamma=2.0000`, `dz=0.1000`, `gain=-3.0000`**; vel err `@[0.35, 0.65, 0.95]` = **`0.00% / 0.00% / 0.00%`** (vs `239.8%` linear at `0.35`) |
| **v1.4 Action-Warp (steering lean + trigger kick + MV+Depth)** | steer `0.345°/0.247°` → `0.002°` @ 160 ms; kick `+0.180° / +0.4% FOV` → `0.0006°`; **`0/134,848`** char mismatches, **`0`** leaks |
| **v1.4 Reactive 144–300 Hz reticle + input-read align** | off bit-exact; `136` pulse diffs strictly inside `±20 px` (`0` outside); `x10` reticle **`0.020–0.038 ms`**; `input_read_offset = 0.250 ms` |
| Continuous warp `t=0.25..1.0` | **0 backward steps**, **0.00000°** max jitter |
| Lead-buffer zero-jitter control law | calib err **0.00 %**, locked; max backward jump **0.0390°**; onset **16.7 ms**; max overscan **1.0200×**; rest warp **0.0000°** |
| MFG + Reflex 2 `x4` cadence (30→120 FPS) | real interval **33.94 ms** avg (target 33.33); 21 warps; **0** UI mismatches; GPU median **0.101–0.104 ms**; PSNR **54.93–55.48 dB** |
| Coupled `x10` test (30→300 FPS) | steady residual **0.00000°**; stop overshoot **0.01275°**; reversal **3.333 ms**; GPU residual + fg-lock **0.093 ms** (`v1.0: 0.223 ms`); **0** interior mismatches / **0** leaks |

### Controlled `make bench` — 30 FPS and 60 FPS synthetic 1080p workloads

30 FPS (budget 33.33 ms; measured 33.43 ms GPU/frame; 379 warp passes; 24 frames):

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) |
|---|---:|---:|---:|---:|
| `OFF (3q)` | 100.753 | 101.079 | 101.151 | 34.268 |
| `ON` | 34.881 | 35.038 | 36.234 | 34.455 |
| `ON_PLUS_BOOST` | 35.319 | 35.910 | 35.931 | 34.628 |
| `ULTRA_LOW_LATENCY` | 35.391 | 35.853 | 35.943 | 34.989 |

60 FPS (budget 16.67 ms; measured 16.64 ms GPU/frame; 189 warp passes; 36 frames):

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) |
|---|---:|---:|---:|---:|
| `OFF (3q)` | 50.478 | 50.685 | 50.698 | 18.071 |
| `ON` | 18.379 | 19.952 | 20.048 | 17.780 |
| `ON_PLUS_BOOST` | 18.090 | 19.134 | 19.890 | 17.864 |
| `ULTRA_LOW_LATENCY` | 18.129 | 18.538 | 19.407 | 17.776 |

### Coupled `x10` 30 → 300 FPS zero-holdback extrapolation (`make bench`)

3 real frames, 27 extrapolated subframes at 3.333 ms/subframe:

| Metric | Result |
|---|---|
| Subframe interval avg (min / max) | **3.348 ms** (2.917 / 3.750 ms) |
| GPU per residual warp median (max) | **0.018 ms** (0.020 ms, **5.17× faster** than `v1.0.0`, PSO-specialized!) |
| Steady-turn residual | **0.00000°** |
| Sudden-stop overshoot | **0.01275°** |
| Hard-reversal response | **3.333 ms** (one subframe) |
| Max overscan | **1.0261×** |
| Input-to-display slot vs 30 FPS holdback | **3.333 ms** vs **33.33 ms** |

## Quick start

```sh
make clean && make test
make bench
lipo -info build/libmetal_reflex.dylib
```

The build embeds `shaders/reflex_warp.metal` into `build/reflex_shader_embed.h`, compiles the universal `arm64 + x86_64` dylib with `-Wall -Wextra -Werror`, and runs all 17 headless GPU tests. `make bench` runs the controlled 30/60 FPS pacing sweeps and the coupled `x10` extrapolation cadence.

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
wp.mv_scale_x = 1.0f / (float)W;     /* v1.0 MV+Depth character-only lock: */
wp.mv_scale_y = 1.0f / (float)H;     /*      near moving road stays unlocked */
wp.fg_static_mv_max_px = 0.0f;       /* <= 0 => auto-derived from rotation */
metal_reflex_encode_frame_warp_mv(ctx, cb, color_in, depth_in, mv_tex, hud_tex,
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
- [ADR-007: MV+Depth Character-Only Lock & Idle Overscan Release](docs/ADR/ADR-007-v1-mv-depth-character-lock-and-idle-zoom-release.md)
- [ADR-008: SRAM-Tiled FG Lock & Pure-Rotation Fast Path](docs/ADR/ADR-008-sram-tiled-fg-lock-and-pure-rotation-fastpath.md)
- [ADR-009: Early UI Return, Division-Free 3D, SIMD MV & Driving Gate](docs/ADR/ADR-009-early-ui-division-free-3d-simd-mv-and-driving-gate.md)
- [ADR-010: PSO Specialization & Nonlinear Stick Curve](docs/ADR/ADR-010-pso-specialization-and-nonlinear-stick-curve.md)
- [ADR-011: Action-Warp, Reactive Reticle & Input-Read Alignment](docs/ADR/ADR-011-action-warp-reactive-reticle-and-input-read-alignment.md)
- [Integration Guide](docs/INTEGRATION.md) — copy-pasteable C (`dlopen`), Objective-C, Rust FFI, and `libmetal_mfg` pairing.
- [Engineering Chronicle](docs/CHRONICLE.md) — dated v0.1 → v1.4 history with real M4 Max GPU timings, PSNR, calibration accuracy, and benchmark tables.
