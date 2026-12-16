# Engineering Chronicle — `metal-reflex` v0.1 → v1.0

All measurements below are real runs on **Apple M4 Max**, macOS, headless (`make test` / `make bench`; no GUI windows). GPU timings are `MTLCommandBuffer.GPUEndTime - GPUStartTime` medians unless noted. Benchmarks and latency traces vary slightly with GPU clock state and OS scheduling; representative captured outputs are recorded verbatim. The test executable itself completes in ~1.4 s (headless, brief GPU work).

Repository dates follow commit timestamps (`+0100`); v1.0.0 landed on 2026-12-16.

---

## v0.1 — Initial Metal Reflex 1 & Reflex 2 (2026-12-15 00:02, commit `86d0499`)

**Scope**

- Engine-agnostic C11 / Objective-C / MSL 3.2 library.
- Reflex 1: `MTLSharedEvent` 1-in-flight pacing with adaptive CPU/GPU sleep right before input sampling.
- Reflex 2: late-latch rotational camera reprojection warp + border clamp/extension.
- Initial C API without modes/latency percentiles/depth warp; native-architecture dylib build.

**`make test` — Apple M4 Max**

| Check | Real result |
|---|---|
| Reflex 2 rotational frame warp @ 1080p | GPU **0.043 ms**; unwarped PSNR **22.97 dB** → warped **57.21 dB** (**+34.24 dB**) |
| Reflex 1 pacing (3-in-flight baseline vs Reflex 1-in-flight) | naive_3q **1.08 ms** → reflex_1q **0.68 ms**; saved **0.40 ms** (**37.0 %** reduction); `ema_gpu = 0.42 ms` |

**Observations**

- Pure rotational warp already achieved ~57 dB PSNR at negligible GPU cost, but lacked translation/parallax handling and had only a plain clamp border extension.
- Pacing showed the right direction, but CPU/GPU estimates used only raw EMA (no p90 tail protection), there was no runtime mode selection, and the dylib was single-architecture.
- No `make bench` tool yet; no 30/60 FPS controlled latency tables in v0.1.

---

## v0.2 — p90 Pacer, Target FPS, Depth-Aware 3D Warp + Crisp UI (2026-12-15 00:48, commit `7131f6c`)

**Scope**

- Reflex 1: EMA + 32-frame rolling **p90** estimates (`max(ema, p90)`), optional unified `target_fps` cap, latency stage stats.
- Reflex 2: optional depth-aware 3D rotational + translational warp (`R32Float`, forward/reversed-Z, near/far, `delta_pos[3]`).
- Crisp post-warp 1:1 UI overlay composited after world reprojection so HUD/reticle pixels stay bit-exact.
- Universal `arm64 + x86_64` dylib with MSL 3.2 shader embedded in the binary (`build/reflex_shader_embed.h`).

**`make test` — Apple M4 Max**

| Check | Real result |
|---|---|
| Rotational warp @ 1080p | GPU median **0.053 ms** (max 0.149 ms); unwarped **22.97 dB** → warped **57.21 dB** (+34.24 dB) |
| Depth+UI 3D warp @ 1080p | GPU median **0.104 ms**; world PSNR **56.72 dB** (unwarped 11.44 dB, **+45.28 dB**); UI opaque pixels **110,304**, mismatches **0** (bit-exact); world pixels changed **1,963,279** |
| Reflex 1 pacing | naive_3q **2.09 ms** → reflex_1q **0.84 ms**; saved **1.25 ms** (**59.7 %** reduction) |
| Reflex 1 stats | `ema_cpu=0.016 ms`, `p90_cpu=0.023 ms`; `ema_gpu=0.722 ms`, `p90_gpu=1.225 ms`; `in→submit=0.014 ms`, `submit→gpu_done=0.942 ms`, `in→gpu_done=0.957 ms`; `paced=12`, `warped=588` |
| `target_fps=120` pacing cap sanity | avg interval **10.315 ms** (target 8.333 ms; min 8.331 ms, max 11.214 ms; 12 frames span 113.46 ms); `p90_cpu=0.213 ms` |

**Observations**

- Depth-aware re-projection lifted translation-heavy test scene from 11.44 dB to 56.72 dB with zero HUD mismatches.
- Universal dylib validated with `lipo -info`: `x86_64 arm64`; safe for Rosetta/Wine/Metal bridges.
- Still no runtime modes (`OFF`/`ON`/`ON_PLUS_BOOST`), no latency percentiles, no foreground protection on silhouettes, no MFG residual helper, and no controlled bench tool.

---

## v0.3 — Modes, Latency Percentiles, Foreground-Safe Warp, MFG Residual Warp, Bench (2026-12-15 02:24, commit `f1f65bf`)

**Scope**

- `MetalReflexMode`: `OFF`, `ON` (default), `ON_PLUS_BOOST` with burst-driven dynamic safety-margin tightening.
- Rolling 128-frame input-to-photon latency percentiles: `p50`, `p95`, `p99`, `min`; `metal_reflex_reset_latency_stats()`.
- Foreground-protected 3D warp: 3×3 depth-gradient silhouette detector, nearest-consistent 3×3 depth-hypothesis resolution, depth-similarity bilateral colour gather, bilateral edge-aware border/disocclusion fill.
- `metal_reflex_compute_mfg_residual_warp()` for MFG-generated frames (residual `(1 - t) * delta`, optional angular-velocity override).
- `tools/reflex_bench.m`: calibrated synthetic 1080p GPU workloads at 30 FPS and 60 FPS, comparing `OFF(3q)`, `ON`, `ON_PLUS_BOOST`.

**`make test` — Apple M4 Max**

| Check | Real result |
|---|---|
| Rotational warp @ 1080p | GPU median **0.024 ms** (max 0.024 ms); **22.97 → 57.21 dB** (+34.24 dB) |
| Depth+UI 3D warp @ 1080p | GPU median **0.093 ms**; world **56.72 dB** (unwarped 11.44 dB, +45.28 dB); UI opaque **110,304**, mismatches **0** |
| Reflex 1 pacing | naive_3q **1.49 ms** → reflex_1q **0.81 ms**; saved **0.68 ms** (**45.6 %**) |
| Reflex 1 stats | `ema_cpu=0.024`, `p90_cpu=0.031`; `ema_gpu=0.673`, `p90_gpu=0.807`; `in→submit=0.029`, `submit→gpu_done=0.980`, `in→gpu_done=1.010 ms`; `paced=12`, `warped=602` |
| `target_fps=120` cap sanity | avg **10.007 ms** (target 8.333 ms; min 8.333, max 11.223; span 110.08 ms); `p90_cpu=0.200 ms` |
| Mode OFF (`OFF`, 40 frames) | p50 **5.348 ms**, p95 **7.875 ms**, p99 **8.138 ms**, min **2.230 ms** (`ema_gpu=1.903`, `p90_gpu=2.275`, `ema_cpu=0.443`) |
| Mode ON | p50 **3.173 ms**, p95 **5.698 ms**, p99 **6.043 ms**, min **2.167 ms** (`ema_gpu=1.790`, `p90_gpu=2.397`, `ema_cpu=0.385`) |
| Mode ON_PLUS_BOOST | p50 **2.292 ms**, p95 **4.866 ms**, p99 **5.263 ms**, min **2.157 ms** (`ema_gpu=1.829`, `p90_gpu=2.407`, `ema_cpu=0.387`) |
| Mode summary | OFF→ON saved p50 **2.175 ms**, p95 **2.177 ms**, p99 **2.096 ms**; ON→BOOST p50 delta **0.881 ms** |
| MFG residual warp @ t=0.50 | unwarped **23.32 dB** → warped **56.47 dB** (**+33.15 dB**) |
| Foreground-protected warp @ 1080p | GPU median **0.084 ms**; background pixels **1,899,322**, foreground colour leaks **27** (single-texel silhouette tolerance); foreground interior PSNR **99.00 dB** (full 24.40 dB); disoccluded background samples **58,878**, silhouette PSNR **33.42 dB** |

**`make bench` v0.3 (real captured run)** — `depth+3D warp pass = 0.0862 ms @ 1080p`

**Controlled 30 FPS workload** (budget 33.33 ms; measured 33.54 ms GPU/frame; 364 warp passes; 24 frames; CPU sim 0.50 ms; safety margin 1.50 ms)

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) | avg frame (ms) | ema GPU (ms) | ema CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OFF (3q) | 100.346 | 100.486 | 100.502 | 34.184 | 33.48 | 33.464 | 0.621 |
| ON | 34.206 | 36.842 | 36.895 | 31.034 | 36.05 | 32.760 | 0.638 |
| ON_PLUS_BOOST | 34.369 | 35.523 | 36.333 | 31.415 | 36.87 | 32.865 | 0.711 |

**Controlled 60 FPS workload** (budget 16.67 ms; measured 20.52 ms GPU/frame; 205 warp passes; 36 frames; CPU sim 0.50 ms; safety margin 1.50 ms)

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) | avg frame (ms) | ema GPU (ms) | ema CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OFF (3q) | 71.576 | 80.373 | 80.437 | 19.421 | 22.72 | 25.267 | 0.685 |
| ON | 27.108 | 30.146 | 30.217 | 22.205 | 30.67 | 25.786 | 0.728 |
| ON_PLUS_BOOST | 27.283 | 30.450 | 31.149 | 23.721 | 29.72 | 26.219 | 0.612 |

**Observations**

- At 30 FPS, removing the 3-frame queue cut p50 input-to-photon latency by **66.14 ms** (100.346 → 34.206 ms), matching the expected ~2 frame periods of queued GPU work.
- Foreground-protected warping kept palette leaks to 27 tolerance pixels out of ~1.9 M background pixels and preserved foreground interior at 99 dB.
- Percentiles expose tails that averages hide: `OFF` at 30 FPS has p99 100.502 ms vs `ON` 36.895 ms.

---

## v0.4 — Full Traceability Docs, Integration Guide, MFG + Reflex 2 x4 Cadence Test (2026-12-15, current `main`)

**Scope**

- Complete traceability documentation: `docs/ARCHITECTURE.md`, `docs/ADR/ADR-001-p90-low-latency-pacing.md`, `docs/ADR/ADR-002-foreground-safe-3d-frame-warp.md`, `docs/INTEGRATION.md`, `docs/CHRONICLE.md`.
- README index into `docs/`.
- `tests/test_reflex_gpu.m` Test 8: full **30 FPS → 120 FPS (`×4`) cadence simulation**:
  - Reflex 1 (`target_fps = 30.0`, 1-in-flight) paces real frames.
  - Between each real frame, three intermediate MFG frames at `t = 0.25, 0.50, 0.75` are warped with `metal_reflex_compute_mfg_residual_warp()` + `metal_reflex_encode_frame_warp_ex()` using the latest camera input, generated depth (`R32Float` reversed-Z), and crisp HUD overlay.
  - Verifies 0 HUD mismatches, PSNR, and `<0.25 ms` median GPU per warp over 7 cycles (21 intermediate warps, 7 real frames).
- `tools/reflex_bench.m` banner updated to v0.4.

**`make test` — Apple M4 Max (real final-run capture)**

| Check | Real result |
|---|---|
| Build | `-Wall -Wextra -Werror`, **0 warnings / 0 errors** |
| Universal dylib | `lipo -info build/libmetal_reflex.dylib` → **x86_64 arm64** |
| Test runtime | ~**1.43 s** headless wall clock (`make test` executable), brief GPU work |
| Rotational warp @ 1080p | GPU median **0.034 ms** (max 0.178 ms); **22.97 → 57.21 dB** (+34.24 dB) |
| Depth+UI 3D warp @ 1080p | GPU median **0.111 ms**; world **56.72 dB** (unwarped 11.44 dB, +45.28 dB); UI opaque **110,304**, mismatches **0**; world pixels changed **1,963,279** |
| Reflex 1 pacing | naive_3q **2.36 ms** → reflex_1q **1.17 ms**; saved **1.19 ms** (**50.3 %**) |
| Reflex 1 stats | `ema_cpu=0.057`, `p90_cpu=0.088`; `ema_gpu=0.958`, `p90_gpu=1.068`; `in→submit=0.029`, `submit→gpu_done=1.252`, `in→gpu_done=1.280 ms`; `paced=12`, `warped=602` |
| `target_fps=120` cap sanity | avg **10.058 ms** (target 8.333 ms; min 8.333, max 11.215; span 110.64 ms); `p90_cpu=0.205 ms` |
| Mode OFF | p50 **8.050 ms**, p95 **12.814 ms**, p99 **13.395 ms**, min **3.852 ms** (`ema_gpu=3.540`, `p90_gpu=4.307`, `ema_cpu=0.714`) |
| Mode ON | p50 **4.693 ms**, p95 **8.783 ms**, p99 **9.892 ms**, min **2.726 ms** (`ema_gpu=2.929`, `p90_gpu=3.812`, `ema_cpu=0.445`) |
| Mode ON_PLUS_BOOST | p50 **3.486 ms**, p95 **8.135 ms**, p99 **8.660 ms**, min **2.311 ms** (`ema_gpu=2.779`, `p90_gpu=3.759`, `ema_cpu=0.393`) |
| Mode summary | OFF→ON saved p50 **3.357 ms**, p95 **4.031 ms**, p99 **3.504 ms**; ON→BOOST p50 delta **1.207 ms** |
| MFG residual warp @ t=0.50 | unwarped **23.32 dB** → warped **56.47 dB** (+33.15 dB) |
| Foreground-protected warp @ 1080p | GPU median **0.086 ms**; background **1,899,322**, colour leaks **27**; foreground interior PSNR **99.00 dB** (full 24.40 dB); disoccluded samples **58,878**, silhouette PSNR **33.42 dB** |
| **MFG + Reflex 2 x4 cadence** (30 → 120 FPS) | real-frame interval avg **34.12 ms** (target 33.33 ms; min 33.36, max 34.96 ms) over 7 paced frames; 21 intermediate warps; UI opaque pixels **110,304**, mismatches **0**; median GPU/warp **t=0.25: 0.144 ms**, **t=0.50: 0.154 ms**, **t=0.75: 0.144 ms** (median per t all `< 0.25 ms`; individual OS/GPU scheduling outliers up to 3.111 ms appear occasionally in this shared system); PSNR **t=0.25: 55.48 dB**, **t=0.50: 54.93 dB**, **t=0.75: 55.40 dB** |

**`make bench` v0.4 (real captured run)** — `depth+3D warp pass = 0.1263 ms @ 1080p`

**Controlled 30 FPS workload** (budget 33.33 ms; measured 28.10 ms GPU/frame; 229 warp passes; 24 frames; CPU sim 0.50 ms; safety margin 1.50 ms)

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) | avg frame (ms) | ema GPU (ms) | ema CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OFF (3q) | 84.051 | 90.207 | 90.343 | 36.149 | 28.46 | 28.093 | 0.641 |
| ON | 31.777 | 34.073 | 34.258 | 26.917 | 32.36 | 29.588 | 0.715 |
| ON_PLUS_BOOST | 30.890 | 34.025 | 35.152 | 26.167 | 33.33 | 28.858 | 0.732 |

**Controlled 60 FPS workload** (budget 16.67 ms; measured 9.99 ms GPU/frame; 88 warp passes; 36 frames; CPU sim 0.50 ms; safety margin 1.50 ms)

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) | avg frame (ms) | ema GPU (ms) | ema CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OFF (3q) | 33.822 | 37.429 | 37.712 | 11.239 | 11.25 | 10.694 | 0.724 |
| ON | 15.677 | 19.662 | 20.526 | 7.886 | 13.39 | 11.169 | 0.782 |
| ON_PLUS_BOOST | 13.638 | 20.211 | 20.973 | 9.918 | 15.06 | 11.138 | 0.942 |

**Observations**

- The x4 cadence path adds 3 lightweight compute dispatches per real frame (at `t = 0.25/0.50/0.75`); each residual warp remains far cheaper than a 120 Hz present slot (8.33 ms) and preserves HUD bit-exactness on every generated frame.
- Across versions, rotational PSNR (57.21 dB) and depth+UI world PSNR (56.72 dB) are stable; the v0.3/v0.4 work added foreground protection and MFG residual correction without regressing the core warp.
- Bench numbers shift by a few ms between runs with GPU clock/calibration state, but the mode ordering is consistent: `OFF(3q)` adds 1–2 full frame periods of latency; `ON` collapses input-to-photon to roughly one frame; `ON_PLUS_BOOST` trims a little more from the tail during rapid bursts.

---

## v0.4 Field Telemetry — Hardware `presentedTime` Probe & Fixed-Gain Warp Lesson

**Date:** 2026-12-15

### Hardware Input-to-Photon Measurement (Live 30→120 FPS x4 Session on M4 Max)

An experimental hardware probe measured wall-clock delta from raw USB gamepad stick onset (`|rx| > 0.25`, `CACurrentMediaTime()`) directly to Apple Metal's physical display timestamp (`MTLDrawable.presentedTime` via `addPresentedHandler:`):

| Path | Sampled hardware input-to-photon (ms) | Median |
|---|---:|---:|
| First real frame (`first_real_presented`) | 47.8, 50.7, 63.5, 65.9, 73.5, 76.7, 79.3, 80.9 | **~65 ms** |
| First intermediate frame with Reflex 2 Warp (`warp=1`) | 28.0, 31.9, 35.1, 35.7, 36.8, 37.6, 38.1, 39.3 | **~35.6 ms** |

### Key Engineering Finding (Root Cause of Camera Jitter with Fixed-Gain Warp)

1. Reflex 2 Warp physically cut ~30 ms off live input-to-photon latency (`~65 ms → ~35.6 ms`, nearly down to a single 30 FPS real frame while outputting 120 FPS).
2. However, driving the warp with a **hardcoded angular gain** (`rx * 0.018 rad`) while warping only intermediate frames (`t = 0.25/0.50/0.75`) and not the real frame (`t = 1.0`) caused visible camera micro-shaking ("earthquake") whenever the hardcoded gain diverged from the game's actual sensitivity/acceleration curve.
3. Disabling the fixed-gain warp immediately eliminated the shake, proving that production Reflex 2 requires:
   - **Online angular-gain auto-calibration** learned directly from the real frame's background motion vectors vs stick/mouse input, and
   - **Continuous late-latch warp across both intermediate AND real frames** so the camera angle advances monotonically with zero step discontinuities, plus
   - **Tighter Reflex 1 queue elimination** (true 1-slot presentation pipeline, sleeping right before input sampling).
   These form the specification for **v0.5**.

---

## v0.5 — Online Camera-Gain Auto-Calibrator, Continuous Zero-Jitter Warp, Ultra-Low-Latency Mode (2026-12-15)

**Scope**

- **GPU camera-motion estimator (`reflex_estimate_camera_mv`)** in `shaders/reflex_warp.metal`:
  - Lightweight MSL 3.2 compute kernel dispatched as one 576-thread threadgroup over a fixed **32 × 18** strided grid (`<0.05 ms` target at 1080p).
  - Samples engine motion vectors (`RG32Float`/`RG16Float`, `xy = previous_uv - current_uv`, converted to UV via `mv_scale_x/y`); optional `R32Float` depth rejects near foreground samples via a 256-bin threadgroup histogram median (`reversed-Z` and `forward-Z` supported).
  - Computes trimmed mean screen-space UV shift `(mean_du, mean_dv)` (parallel tree reductions + `2.5σ` clipping) **and** exact per-sample `(yaw, pitch)` rotation from each pixel's screen ray to its old ray, avoiding wide-FOV averaging bias.
  - CPU conversion fallback `atan(2 * du * tan_half_fov_x)` / `atan(-2 * dv * tan_half_fov_y)`; prefers FOV-exact per-sample rotation mean when valid.
- **Readback paths:**
  - Synchronous `metal_reflex_measure_camera_from_mv()` (encodes, commits, waits on caller's command buffer) for tests/offline.
  - Non-blocking `metal_reflex_observe_mv_async()` + `metal_reflex_poll_observed_camera()` using an 8-slot shared-memory readback ring and completion-handler generation counter so live renderers never stall on CPU readback.
- **Online camera-gain auto-calibrator** inside `MetalReflexContext`:
  - `metal_reflex_feed_camera_observation()` learns signed `learned_gain_yaw` / `learned_gain_pitch` (rad/s per unit input) via damped EMA (`alpha = 0.25`) with `0.08` deadzone, `[0.05, 20] rad/s` coherence bounds (ignores menus/camera cuts), and innovation gate `max(0.6 * |gain|, 0.75 rad/s)`.
  - `camera_gain_confidence` in `[0,1]` starts at 0 and rises `conf += 0.15 * (1 - conf)` per coherent frame; exposed with learned gains in `MetalReflexStats`. Warps remain exactly zero until calibrated.
- **Live input ring + continuous late-latch warp:**
  - `metal_reflex_record_live_input()` records 250–1000 Hz timestamped samples in a 512-entry ring.
  - `metal_reflex_compute_continuous_warp(ctx, frame_render_time_s, present_time_s, ...)` integrates learned angular velocity over `[render, present]` per axis, scales by confidence, and applies smooth monotonic saturation `conf * 3.5° * tanh(raw / 3.5°)`.
  - Works for **both** MFG intermediate frames (`t = 0.25/0.50/0.75`) and real frames (`t = 1.0`), eliminating cadence boundary steps.
- **Ultra-low-latency mode:** `METAL_REFLEX_MODE_ULTRA_LOW_LATENCY = 3`, forcing `max_frames_in_flight = 1`, `0.35 ms` safety margin (shrinking toward `0.18 ms` during rapid bursts), and aggressive `max(EMA, p90)` pacing.
- **Verification:** Tests 9 (GPU MV estimator + async path) and 10 (20-frame calibration + zero-jitter continuity) added to `tests/test_reflex_gpu.m`; Test 5 and `tools/reflex_bench.m` extended with `ULTRA_LOW_LATENCY`. Test 8 now runs a short hot-clock warmup before each timed cadence warp because headless DVFS idle gaps could otherwise double single-dispatch GPU timings above the 0.25 ms test bound.
- **Docs:** `docs/ADR/ADR-003-online-camera-gain-and-continuous-warp.md`, updated `docs/ARCHITECTURE.md`, `docs/INTEGRATION.md`, `README.md`.

**`make clean && make test && make bench && lipo -info` — Apple M4 Max (real final-run capture)**

| Check | Real result |
|---|---|
| Build | `-Wall -Wextra -Werror`, **0 warnings / 0 errors** |
| Universal dylib | `lipo -info build/libmetal_reflex.dylib` → **x86_64 arm64** |
| Test executable runtime | ~**1.15 s** headless wall clock, brief GPU work |
| Rotational warp @ 1080p | GPU median **0.044 ms** (max 0.045 ms); **22.97 → 57.21 dB** (+34.24 dB) |
| Depth+UI 3D warp @ 1080p | GPU median **0.174 ms**; world **56.72 dB** (unwarped 11.44 dB, +45.28 dB); UI opaque **110,304**, mismatches **0**; world pixels changed **1,963,279** |
| Reflex 1 pacing | naive_3q **2.67 ms** → reflex_1q **0.76 ms**; saved **1.92 ms** (**71.7 %**) |
| Reflex 1 stats | `ema_cpu=0.023`, `p90_cpu=0.035`; `ema_gpu=0.557`, `p90_gpu=0.564`; `in→submit=0.010`, `submit→gpu_done=0.737`, `in→gpu_done=0.747 ms`; `paced=12`, `warped=602` |
| `target_fps=120` cap sanity | avg **11.144 ms** (target 8.333 ms; min 10.442, max 11.222; span 122.58 ms); `p90_cpu=0.200 ms` |
| Mode OFF | p50 **5.467 ms**, p95 **5.530 ms**, p99 **5.605 ms**, min **2.369 ms** (`ema_gpu=1.850`, `p90_gpu=1.846`, `ema_cpu=0.414`) |
| Mode ON | p50 **3.439 ms**, p95 **3.572 ms**, p99 **3.585 ms**, min **2.334 ms** (`ema_gpu=1.800`, `p90_gpu=1.793`, `ema_cpu=0.375`) |
| Mode ON_PLUS_BOOST | p50 **2.272 ms**, p95 **2.387 ms**, p99 **2.433 ms**, min **2.203 ms** (`ema_gpu=1.795`, `p90_gpu=1.781`, `ema_cpu=0.380`) |
| Mode ULTRA_LOW_LATENCY | p50 **2.224 ms**, p95 **2.241 ms**, p99 **2.434 ms**, min **2.199 ms** (`ema_gpu=1.749`, `p90_gpu=1.701`, `ema_cpu=0.376`) |
| Mode summary | OFF→ON saved p50 **2.027 ms**, p95 **1.958 ms**, p99 **2.020 ms**; ON→BOOST p50 delta **1.168 ms**; ON→ULTRA p50 delta **1.215 ms** |
| MFG residual warp @ t=0.50 | unwarped **23.32 dB** → warped **56.47 dB** (+33.15 dB) |
| Foreground-protected warp @ 1080p | GPU median **0.165 ms**; background **1,899,322**, colour leaks **27**; foreground interior PSNR **99.00 dB** (full 24.40 dB); disoccluded samples **58,878**, silhouette PSNR **33.42 dB** |
| MFG + Reflex 2 x4 cadence (30 → 120 FPS) | real-frame interval avg **34.05 ms** (target 33.33; min 33.34, max 34.91) over 7 paced frames; 21 intermediate warps; UI opaque **110,304**, mismatches **0**; median GPU/warp **t=0.25: 0.107 ms**, **t=0.50: 0.119 ms**, **t=0.75: 0.107 ms** (max 0.178 ms); PSNR **t=0.25: 55.48 dB**, **t=0.50: 54.93 dB**, **t=0.75: 55.40 dB** |
| **Test 9 — GPU MV camera estimator @ 1080p** | 32×18 grid, central stationary foreground occluder (different depth) over rotating background; GPU median **0.0325 ms** (`<0.05 ms` target, `<0.10 ms` test limit); recovered yaw **2.500°** (true 2.500°, err **0.00 %**), pitch **-1.500°** (true -1.500°, err **0.00 %**); async observe+poll `ok`, err yaw **0.00 %**, pitch **0.00 %** |
| **Test 10 — Online gain auto-calibration (20 frames)** | unknown game with inverted X: learned yaw **-2.4010** (true **-2.40**, err **0.04 %**), learned pitch **1.6002** (true **1.60**, err **0.01 %**), confidence **0.946**; camera-cut and menu outlier frames rejected |
| **Test 10 — Continuous warp continuity** | uncalibrated warp exactly zero; total camera angle `t=0.25→1.0` = **[1.3508, 2.5745, 3.5938, 4.3923]°**; **0 backward steps**, **max_jitter_deg = 0.00000°** (`<0.05°`) |

**`make bench` v0.5 (real captured run)** — `depth+3D warp pass = 0.0806 ms @ 1080p`

**Controlled 30 FPS workload** (budget 33.33 ms; measured 33.25 ms GPU/frame; 406 warp passes; 24 frames; CPU sim 0.50 ms; safety margin 1.50 ms)

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) | avg frame (ms) | ema GPU (ms) | ema CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OFF (3q) | 99.420 | 100.194 | 100.280 | 34.214 | 33.13 | 32.980 | 0.613 |
| ON | 34.687 | 34.954 | 34.964 | 33.795 | 40.53 | 33.444 | 0.616 |
| ON_PLUS_BOOST | 34.225 | 34.937 | 34.973 | 34.079 | 40.71 | 33.439 | 0.615 |
| ULTRA_LOW_LAT | 34.449 | 34.948 | 35.023 | 33.348 | 40.79 | 33.206 | 0.614 |

**Controlled 60 FPS workload** (budget 16.67 ms; measured 16.67 ms GPU/frame; 202 warp passes; 36 frames; CPU sim 0.50 ms; safety margin 1.50 ms)

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) | avg frame (ms) | ema GPU (ms) | ema CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OFF (3q) | 49.754 | 49.918 | 49.932 | 17.408 | 16.61 | 16.600 | 0.559 |
| ON | 17.442 | 18.123 | 18.821 | 17.063 | 20.60 | 16.647 | 0.578 |
| ON_PLUS_BOOST | 17.520 | 18.060 | 18.072 | 16.860 | 21.65 | 16.155 | 0.571 |
| ULTRA_LOW_LAT | 17.836 | 18.168 | 18.174 | 16.837 | 21.62 | 16.652 | 0.630 |

**Observations**

- The v0.4 field failure (hardcoded gain + intermediate-only warp → camera earthquake) is addressed end-to-end: gain and sign are learned online from GPU motion vectors (with non-blocking shared-buffer readback), confidence gates warping to exact zero before calibration, and a single timestamped continuous integral drives both intermediate and real frames with zero backward steps.
- The MV estimator measured **0.0325 ms** median at 1080p in the final capture (as low as **0.0184 ms** in a hotter-clock run), well below the 0.05 ms design target. The initial serial single-thread implementation was ~0.41 ms; moving depth median to a threadgroup histogram and trimmed means to parallel tree reductions cut it by >12×.
- Test 10 converged within **0.04 % / 0.01 %** of the true -2.4 / +1.6 rad/s gains in 20 frames even with injected camera-cut and menu frames, and produced **0 backward steps / 0.00000° jitter** across `t = 0.25 → 0.50 → 0.75 → 1.0`.
- `ULTRA_LOW_LATENCY` forced 1-frame queue depth and 0.35 ms margin yielded the lowest test-mode p50 (**2.224 ms** vs **3.439 ms** ON). At the saturated-GPU bench cadences all capped modes sit near one frame period (30 FPS ~34.2–34.7 ms, 60 FPS ~17.4–17.8 ms) and sub-millisecond differences are within run-to-run noise; OFF remains ~3 frame periods behind at 30 FPS and ~3 at 60 FPS.
- Headless GPU DVFS causes wide variance on isolated sub-0.1 ms dispatches (0.10–0.28 ms measured for the same depth+UI warp across runs); Test 8's hot-clock warmup before each timed cadence warp stabilizes it around **0.11 ms** per warp in the final capture. Rotation PSNR (57.21 dB), depth+UI world PSNR (56.72 dB), HUD bit-exactness (0 mismatches), and foreground leak count (27) remain unchanged from v0.3/v0.4.

---

## v0.6 — Zero-Jitter Complementary Lead-Buffer Warp & Perspective-Exact Overscan (2026-12-15)

**Scope**

- **Perspective-exact overscan zoom + mirrored-blur OOB fallback (`shaders/reflex_warp.metal`, `src/metal_reflex.m`):**
  - Exact 4-corner perspective solver `metal_reflex_compute_required_overscan()` (14-iteration binary search, ~30 ns CPU) computing the minimum uniform zoom factor so rotated rays stay strictly inside `[0, 1]²` (packed into `ReflexWarpUniforms.inv_zoom`, preserving the 64-byte uniform layout).
  - Replaced constant-column `clamp_to_edge` out-of-bounds fill (which produced 1-pixel stretched horizontal border strips) with `address::mirrored_repeat` + 7-tap OOB-distance-scaled soft directional blur and subtle vignette feathering.
- **Engine-agnostic complementary lead-buffer controller (`include/metal_reflex.h`, `src/metal_reflex.m`):**
  - `metal_reflex_record_relative_delta()`: 1000 Hz relative pointer delta ingestion.
  - `metal_reflex_on_real_frame_observed()`: 4-frame delay-aligned, sign-locked mouse gain calibrator (locks after 16 steady-direction samples) + per-real-frame realized-rotation drain budget.
  - `metal_reflex_compute_lead_warp()`: complementary lead-buffer update (`+gain * dm_step - obs / M`) cancelling real-frame boundary sawtooth steps identically across interpolated and real frames under 2-frame game pipeline lag and nonlinear sensitivity curves, paired with fast-attack / 1.2 s-hold / slow-release overscan smoothing (zero zoom-breathing, exact `0.0000°` rest warp).
- **Documentation:** `docs/ADR/ADR-004-lead-buffer-zero-jitter-and-overscan-warp.md`, updated `docs/CHRONICLE.md`.

**`make test && make bench && lipo -info` — Apple M4 Max (real final-run capture)**

| Check | Real result |
|---|---|
| Build | `-Wall -Wextra -Werror`, **0 warnings / 0 errors**; universal `x86_64 arm64` dylib |
| Rotational warp @ 1080p | GPU median **0.044 ms** (max 0.045 ms); **22.97 → 57.21 dB** (+34.24 dB) |
| **Test 11 — Overscan + Mirrored-Blur Edge Guard @ 2.2°** | `req_zoom = 1.0908×`; `src_hgrad = 0.165` → `overscan_hgrad = 0.166`, `mirrored_hgrad = 0.238` (**0** flat 1-px border streaks) |
| **Test 12 — Lead-Buffer Zero-Jitter Control Law** (2-frame lag, nonlinear curve, start/steady/stop/reverse) | `calib_err = 0.00%` (`locked = 1`); `max_backward_jump = 0.0758°` (vs `1.533°` naive snapshot delta — **20× reduction**); onset latency **8.3 ms** (1st 120 Hz subframe); `max_overscan = 1.0666×`; `rest_warp = 0.0000°` |
| `make bench` 30 FPS / 60 FPS | 30 FPS: `OFF 99.2 ms → ULTRA 34.4 ms`; 60 FPS: `OFF 50.4 ms → ULTRA 17.0 ms` |

### v0.6.1 Field Refinement (`7da8d72`) — Eliminating 1-Frame Zoom Punch & Raw Mouse HID Spikes

- Live 30→120 FPS mouse testing confirmed 0 border-stretch pixels and 0 backward sign reversals, but surfaced two remaining shake sources unique to mouse-to-stick emulation:
  1. **Instantaneous `1.00× → 1.09×` overscan attack:** jumping zoom by +9% in a single 8 ms frame pushed border pixels outward by ~80 px, reading visually as a camera punch/quake on mouse onset. Fixed by slewing smoothly at `0.04/s` to a steady `~1.046×` margin while calibrated (mirrored-blur handles the brief slew-in).
  2. **Unsmoothed raw mouse HID bursts vs 25 ms velocity-smoothed game input:** clamped `max_warp` to `±1.25°` (`0.0218 rad`) and added a `10 ms` critically-damped output filter on `smooth_warp_yaw/pitch`, dropping `max_backward_jump` further from `0.0758°` → **`0.0434°`** (`rest_warp = 0.0015°`, `max_overscan = 1.0464×`, all 12 GPU tests PASS).

### v0.6.2 Field Study (`1a25628`) — 125 Hz USB Mouse EMA & Third-Person vs FPS Architectural Boundary

- Added a `12 ms` velocity-EMA + `4 ms` output filter with `20 ms` idle zeroing (`max_backward_jump = 0.0390°`, `onset = 16.7 ms`, `rest_warp = 0.0000°`, 12/12 GPU tests PASS).
- Live hot-toggle A/B testing (`0` = warp OFF, `+1` = warp ON, `-1` = sign flip, `2` = per-subframe trace) on a 30→120 FPS third-person host without engine camera hooks established a key architectural boundary:
  - `mode 0` (warp OFF) showed zero camera shake; `mode +1` shook; `mode -1` shook worse (proving sign alignment was exact).
  - **Root cause:** In a third-person viewport where the foreground avatar stays anchored at screen center while the camera orbits around it, a full-screen rotational warp without engine-supplied foreground/character separation drags the centered avatar ±35 px laterally whenever mouse velocity fluctuates. True Reflex 2 Frame Warp requires either an FPS camera with post-warp viewmodel/HUD compositing (`metal_reflex_encode_frame_warp_ex` with `ui_tex`/foreground mask) or engine-native camera pose hooks (`Q_present * Q_render^-1`).
  - Meanwhile, the same live trace uncovered **~45–60 ms of zero-artifact host latency** completely outside frame warp: an 8 ms (125 Hz) input polling loop, a 25 ms mouse velocity smoother, VSync `displaySyncEnabled=YES` (`21.6 ms` `nextDrawable` stalls), and 3-drawable WindowServer buffering — all directly eliminated by Reflex 1 + 1000 Hz input + `displaySyncEnabled=NO` + `maximumDrawableCount=2`.

---

## v0.7.0 — Third-Person Foreground-Anchored Depth-Gated Reflex 2 Warp (2026-12-15)

**Scope**
- Added `foreground_lock_depth_m` to `MetalReflexWarpParams` / `ReflexWarpUniforms` (keeping exact 64-byte uniform layout) and depth-gated foreground anchoring in `shaders/reflex_warp.metal` (see [ADR-005](ADR/ADR-005-third-person-foreground-anchored-warp.md)).
- Pixels with `view_z <= foreground_lock_depth_m` stay bit-exact at `uv` (0 character shake), while background pixels warp normally and reject foreground-footprint samples via directional background recovery.

**Verification (`REFLEX_SHARED_GPU=1 ./build/test_reflex_gpu`, Apple M4 Max, 1080p, universal `x86_64 arm64`)**
- **Test 13 — 3rd-Person Foreground-Anchored Warp (`2.5°` yaw, `-0.5°` pitch, `z_fg = 2 m`, `z_bg = 20 m`, `lock = 4 m`):** `fg_mismatches = 0` (0/105,600 character pixels moved), `bg_char_leaks = 0`, `bg_PSNR = 46.97 dB`. All 13 GPU tests PASS.

---

## v0.8.0 — Coupled x10 Zero-Holdback Extrapolation, Auto FG-Lock Depth Detection & 2px Silhouette Feathering (2026-12-15)

**Scope**
- **Coupled extrapolation residual warp (`include/metal_reflex.h`, `src/metal_reflex.m`):** added `MetalReflexExtrapWarpInput` and `metal_reflex_compute_extrap_residual_warp(ctx, input, out_params)`. Computes exact residual `live_delta_since_real_N - alpha * extrap_obs` (explicit delta fields or context calibrated live-input ring + timestamped relative-mouse ring when `use_context_input = true`), `tanh`-clamped to `±2.0°`, forwards depth/foreground-lock fields, and computes exact required overscan zoom via `metal_reflex_compute_required_overscan()`.
- **Automatic central foreground character depth detection (`shaders/reflex_warp.metal`, `src/metal_reflex.m`):** `reflex_estimate_camera_mv` now inspects the central 30% viewport window (`uv.x in [0.35, 0.65]`, `uv.y in [0.30, 0.85]`) using a threadgroup nearness histogram (zero extra GPU pass). Extended `ReflexMvResult` to 40 bytes (`center_nearness_p80`, `suggested_fg_lock_ndc`; `_Static_assert` aligned between Objective-C and MSL). Exposed `suggested_fg_lock_ndc` / `suggested_fg_lock_depth_m` in `MetalReflexStats` and added `metal_reflex_get_suggested_fg_lock_depth(ctx, near_plane, far_plane, depth_reversed_z)` returning a cutoff ~`1.25 * char_z` clamped to `[1.5 m, 8.0 m]`, or `0.0 m` when no distinct central foreground cluster exists.
- **Soft 2-pixel silhouette feathering:** foreground-lock path computes 3x3 foreground coverage; deep interior pixels keep the bit-exact locked fast path while 1-2 px boundary pixels blend a coverage-weighted foreground color over the warped background (`fg_alpha = fg_taps / 9`), removing 1-px staircase aliasing with 0 interior mismatches and 0 background color leaks.
- **Tests & bench:** Test 14 (coupled x10 `30→300 FPS` steady turn / sudden stop / hard reversal + context rings + GPU foreground-lock residual warp), Test 15 (auto FG-lock depth detection Scenes A/B). `tools/reflex_bench.m` banner updated to `v0.8` and new 30 FPS → 300 FPS (`x10`) zero-holdback extrapolation + Reflex 1+2 cadence section added.
- **Docs:** [ADR-006](ADR/ADR-006-coupled-x10-extrapolation-and-auto-fg-lock.md), this chronicle entry.

**`make clean && REFLEX_SHARED_GPU=1 make test` — Apple M4 Max (real final-run capture)**

| Check | Real result |
|---|---|
| Build | `-Wall -Wextra -Werror`, **0 warnings / 0 errors** |
| Universal dylib | `lipo -info build/libmetal_reflex.dylib` → **x86_64 arm64** |
| Rotational warp @ 1080p | GPU median **0.059 ms** (max 0.059 ms); **22.97 → 57.21 dB** (+34.24 dB) |
| Depth+UI 3D warp @ 1080p | GPU median **0.189 ms**; world **56.72 dB** (unwarped 11.44 dB, +45.28 dB); UI opaque **110,304**, mismatches **0**; world pixels changed **1,963,295** |
| Reflex 1 pacing | naive_3q **3.24 ms** → reflex_1q **0.80 ms**; saved **2.44 ms** (**75.3 %**) |
| Reflex 1 stats | `ema_cpu=0.012`, `p90_cpu=0.013`; `ema_gpu=0.678`, `p90_gpu=0.679`; `in→submit=0.012`, `submit→gpu_done=0.779`, `in→gpu_done=0.791 ms`; `paced=12`, `warped=602` |
| `target_fps=120` cap sanity | avg **9.968 ms** (target 8.333 ms; min 8.334, max 11.214; span 109.65 ms); `p90_cpu=0.200 ms` |
| Mode OFF | p50 **6.723 ms**, p95 **6.762 ms**, p99 **6.790 ms**, min **2.713 ms** (`ema_gpu=2.238`, `p90_gpu=2.255`, `ema_cpu=0.380`) |
| Mode ON | p50 **3.887 ms**, p95 **3.964 ms**, p99 **3.983 ms**, min **2.707 ms** (`ema_gpu=2.255`, `p90_gpu=2.272`, `ema_cpu=0.380`) |
| Mode ON_PLUS_BOOST | p50 **2.768 ms**, p95 **2.805 ms**, p99 **2.857 ms**, min **2.719 ms** (`ema_gpu=2.256`, `p90_gpu=2.261`, `ema_cpu=0.382`) |
| Mode ULTRA_LOW_LATENCY | p50 **2.720 ms**, p95 **2.749 ms**, p99 **2.753 ms**, min **2.705 ms** (`ema_gpu=2.248`, `p90_gpu=2.271`, `ema_cpu=0.381`) |
| Mode summary | OFF→ON saved p50 **2.836 ms**, p95 **2.798 ms**, p99 **2.807 ms**; ON→BOOST p50 delta **1.119 ms**; ON→ULTRA p50 delta **1.166 ms** |
| MFG residual warp @ t=0.50 | unwarped **23.32 dB** → warped **56.47 dB** (+33.15 dB) |
| Foreground-protected warp @ 1080p | GPU median **0.093 ms**; background **1,899,322**, colour leaks **27**; foreground interior PSNR **99.00 dB** (full 24.40 dB); disoccluded samples **58,878**, silhouette PSNR **33.42 dB** |
| MFG + Reflex 2 x4 cadence (30 → 120 FPS) | real-frame interval avg **34.20 ms** (target 33.33; min 33.33, max 34.74) over 7 paced frames; 21 warps; UI opaque **110,304**, mismatches **0**; median GPU/warp **t=0.25: 0.104 ms**, **t=0.50: 0.104 ms**, **t=0.75: 0.105 ms** (max 0.110 ms); PSNR **t=0.25: 55.48 dB**, **t=0.50: 54.93 dB**, **t=0.75: 55.40 dB** |
| Test 9 — MV camera estimator @ 1080p | GPU median **0.0233 ms** (32×18 grid), yaw **2.500°** (true 2.500°, err **0.00 %**), pitch **-1.500°** (true -1.500°, err **0.00 %**); async `ok`, err **0.00 % / 0.00 %** |
| Test 10 — online gain calibration + continuous warp | learned yaw **-2.4010** (true -2.40, err **0.04 %**), pitch **1.6002** (true 1.60, err **0.01 %**), confidence **0.946**; angles `[1.3508, 2.5745, 3.5938, 4.3923]°`, **0 backward steps**, **max jitter 0.00000°** |
| Test 11 — overscan + mirrored-blur guard | `req_zoom = 1.0908×`; `src_hgrad = 0.165` → `overscan = 0.166`, `mirrored = 0.238` |
| Test 12 — lead-buffer control law | `calib_err = 0.00%`, `locked = 1`; `max_backward_jump = 0.0390°`; onset **16.7 ms**; `max_overscan = 1.0464×`; `rest_warp = 0.0000°` |
| **Test 13 — 3rd-person fg lock + 2px feather @ 1080p** | GPU **0.147 ms**; `fg_interior_mismatches = 0`; `fg_boundary_pixels = 1356`, `feathered = 1356`; `bg_char_leaks = 0`; `bg_PSNR = 46.97 dB` |
| **Test 14 — coupled x10 extrapolation (30→300 FPS, 3.333 ms/subframe)** | `steady_residual = 0.00000°`; `stop_overshoot = 0.01275°`; `reversal_latency = 3.333 ms` (1 subframe); `max_rev_err = 0.02957°`; `ctx_ring_err = 0.00000°`; `ctx_mouse_err = 0.00000°`; GPU residual+fg_lock **0.145 ms**; `interior_mismatches = 0/102896`; `bg_leaks = 0`; `bg_changed = 1,623,476` |
| **Test 15 — auto FG-lock depth detection** | Scene A (`char z=2.0 m / bg z=20.0 m`): cutoff **2.4985 m** (`suggested_ndc = 0.039062`, `depth_m = 2.4985`); Scene B (`uniform bg z=20.0 m`): cutoff **0.0000 m** (`suggested_ndc = 0.000000`, `depth_m = 0.0000`) |

**`make bench` v0.8 (real captured run)** — `depth+3D warp pass = 0.0858 ms @ 1080p`

**Controlled 30 FPS workload** (budget 33.33 ms; measured 33.36 ms GPU/frame; 379 warp passes; 24 frames; CPU sim 0.50 ms; safety margin 1.50 ms)

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) | avg frame (ms) | ema GPU (ms) | ema CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OFF (3q) | 99.910 | 100.017 | 100.085 | 34.104 | 33.34 | 33.350 | 0.634 |
| ON | 34.609 | 35.029 | 35.059 | 34.445 | 38.91 | 33.820 | 0.634 |
| ON_PLUS_BOOST | 35.132 | 35.242 | 35.337 | 34.602 | 39.68 | 34.013 | 0.631 |
| ULTRA_LOW_LAT | 34.774 | 35.315 | 35.319 | 34.699 | 38.07 | 34.079 | 0.643 |

**Controlled 60 FPS workload** (budget 16.67 ms; measured 16.67 ms GPU/frame; 190 warp passes; 36 frames; CPU sim 0.50 ms; safety margin 1.50 ms)

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) | avg frame (ms) | ema GPU (ms) | ema CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OFF (3q) | 51.201 | 51.369 | 51.377 | 17.777 | 17.10 | 17.077 | 0.571 |
| ON | 17.765 | 19.040 | 19.235 | 17.670 | 19.01 | 17.050 | 0.566 |
| ON_PLUS_BOOST | 17.818 | 18.430 | 18.531 | 17.697 | 20.39 | 17.102 | 0.575 |
| ULTRA_LOW_LAT | 17.776 | 18.267 | 18.333 | 17.709 | 20.69 | 17.048 | 0.568 |

**30 FPS → 300 FPS (`x10`) Zero-Holdback Extrapolation + Reflex 1+2** (3 real frames, 27 extrapolated subframes @ 3.333 ms/subframe)

| Metric | `make bench` capture | `./build/reflex_bench` capture |
|---|---|---|
| subframe interval avg (min / max) | **3.346 ms** (2.957 / 3.710 ms) | **3.355 ms** (2.970 / 3.708 ms) |
| GPU/warp median (max) | **0.094 ms** (0.095 ms) | **0.096 ms** (0.112 ms) |
| steady-turn residual | **0.00000°** | **0.00000°** |
| sudden-stop overshoot | **0.01275°** | **0.01275°** |
| hard-reversal response | **3.333 ms** (1 subframe) | **3.333 ms** (1 subframe) |
| max overscan | **1.0261×** | **1.0261×** |
| paced real frames | 3 | 3 |

**Observations**
- The x10 extrapolation path adds zero distortion during steady turns (`0.00000°` residual) while correcting sudden-stop overshoot to `0.01275°` (tanh saturation residual) and hard reversals in exactly 1 subframe (`3.333 ms`), a 10× improvement over the `33.33 ms` real-frame holdback interval.
- Auto foreground-lock detection adds no GPU pass (`reflex_estimate_camera_mv` stays at `0.0233 ms` median) and cleanly separates a `2.0 m` central character from a `20.0 m` background with a `2.4985 m` cutoff (~`1.25 × 2.0 m`), while reporting `0.0 m` for uniform backgrounds.
- Soft 3×3 coverage feathering anti-aliases all `1356` boundary pixels of the synthetic character box with `0` interior mismatches and `0` background color leaks; background PSNR is unchanged at `46.97 dB`.
- Both `make bench` and the subsequent `./build/reflex_bench` run agree on accuracy/cadence metrics; controlled 30/60 FPS tables vary slightly with GPU clock state as before.

---

## v0.9.0 — Zero-Readback Auto Foreground-Lock & Half-Precision Non-Boundary Color Math (2026-12-15)

**Scope**

- **Zero-readback GPU auto foreground-lock (`include/metal_reflex.h`, `src/metal_reflex.m`):**
  - Appended `bool auto_foreground_lock` to `MetalReflexWarpParams` (zero-initialisation preserves legacy behaviour).
  - When `auto_foreground_lock == true`, `foreground_lock_depth_m <= 0.0f`, and `depth_in != NULL`, `metal_reflex_encode_frame_warp_ex()` reads the latest GPU MV-estimator suggestion (`ctx->suggested_fg_lock_ndc`) and decodes it with the frame's `near_plane`, `far_plane`, and `depth_reversed_z`, clamping the cutoff to `[1.5 m, 8.0 m]`. Third-person engines get automatic zero-shake character anchoring with a single boolean flag and no manual depth tuning.
- **Shader micro-optimisation (`shaders/reflex_warp.metal`):**
  - Non-boundary color math on the OOB mirrored-blur fallback and UI compositing uses `half3` intermediates; the opaque UI fast path remains bit-exact and the 64-byte uniform layout is unchanged.
- **Test 16 (`tests/test_reflex_gpu.m`):**
  - End-to-end Scene A (`2.0 m` central character over `20.0 m` rotating background): `metal_reflex_measure_camera_from_mv()` publishes the suggestion, then `metal_reflex_encode_frame_warp_ex()` is called with `foreground_lock_depth_m = 0.0f` and `auto_foreground_lock = true`. Asserts automatic locking, zero background character leaks, and `bg_PSNR > 44.0 dB`.
- **Documentation:** refreshed `README.md`, `docs/ARCHITECTURE.md`, `docs/INTEGRATION.md`, and this chronicle with v0.9.0 hero summary, measured M4 Max tables, and a complete C integration snippet covering Reflex 1 + Reflex 2 + coupled `metal-mfg` v0.9 `x10` extrapolation.
- **Bench banner:** `tools/reflex_bench.m` now reports `v0.9`.

**`make clean && REFLEX_SHARED_GPU=1 make test` — Apple M4 Max (real final-run capture)**

| Check | Real result |
|---|---|
| Build | `-Wall -Wextra -Werror`, **0 warnings / 0 errors** |
| Universal dylib | `lipo -info build/libmetal_reflex.dylib` → **x86_64 arm64** |
| Rotational warp @ 1080p | GPU **0.059 ms** avg (max 0.060 ms); **22.97 → 57.21 dB** (+34.24 dB) |
| Depth+UI 3D warp @ 1080p | GPU **0.189 ms**; world **56.72 dB** (unwarped 11.44 dB, +45.28 dB); UI opaque **110,304**, mismatches **0**; world pixels changed **1,963,296** |
| Reflex 1 pacing | naive_3q **3.32 ms** → reflex_1q **0.79 ms**; saved **2.53 ms** (**76.2 %** reduction) |
| Reflex 1 stats | `ema_cpu=0.011`, `p90_cpu=0.013`; `ema_gpu=0.676`, `p90_gpu=0.678`; `in→submit=0.009`, `submit→gpu_done=0.778`, `in→gpu_done=0.787 ms`; `paced=12`, `warped=602` |
| `target_fps=120` cap sanity | avg **9.961 ms** (target 8.333 ms; min 8.334, max 11.208; span 109.57 ms); `p90_cpu=0.200 ms` |
| Mode OFF | p50 **6.731 ms**, p95 **6.755 ms**, p99 **6.790 ms**, min **2.724 ms** (`ema_gpu=2.249`, `p90_gpu=2.250`, `ema_cpu=0.380`) |
| Mode ON | p50 **3.879 ms**, p95 **3.969 ms**, p99 **4.026 ms**, min **2.716 ms** (`ema_gpu=2.248`, `p90_gpu=2.253`, `ema_cpu=0.378`) |
| Mode ON_PLUS_BOOST | p50 **2.750 ms**, p95 **2.798 ms**, p99 **2.858 ms**, min **2.690 ms** (`ema_gpu=2.247`, `p90_gpu=2.251`, `ema_cpu=0.379`) |
| Mode ULTRA_LOW_LATENCY | p50 **2.719 ms**, p95 **2.742 ms**, p99 **2.764 ms**, min **2.700 ms** (`ema_gpu=2.252`, `p90_gpu=2.257`, `ema_cpu=0.379`) |
| Mode summary | OFF→ON saved p50 **2.851 ms**, p95 **2.786 ms**, p99 **2.764 ms**; ON→BOOST p50 delta **1.129 ms**; ON→ULTRA p50 delta **1.161 ms** |
| MFG residual warp @ t=0.50 | unwarped **23.32 dB** → warped **56.47 dB** (+33.15 dB) |
| Foreground-protected warp @ 1080p | GPU **0.093 ms**; background **1,899,322**, colour leaks **27**; foreground interior PSNR **99.00 dB** (full 24.40 dB); disoccluded samples **58,878**, silhouette PSNR **33.42 dB** |
| Test 8 — MFG + Reflex 2 x4 cadence (30 → 120 FPS) | real-frame interval avg **33.90 ms** (target 33.33; min 33.33, max 34.73) over 7 paced frames; 21 warps; UI opaque **110,304**, mismatches **0**; GPU/warp **t=0.25: 0.103 ms**, **t=0.50: 0.104 ms**, **t=0.75: 0.104 ms** (max 0.106 ms); PSNR **t=0.25: 55.48 dB**, **t=0.50: 54.93 dB**, **t=0.75: 55.40 dB** |
| Test 9 — MV camera estimator @ 1080p | GPU median **0.0230 ms** (32×18 grid), yaw **2.500°** (true 2.500°, err **0.00 %**), pitch **-1.500°** (true -1.500°, err **0.00 %**); async `ok`, err **0.00 % / 0.00 %** |
| Test 10 — online gain calibration + continuous warp | learned yaw **-2.4010** (true -2.40, err **0.04 %**), pitch **1.6002** (true 1.60, err **0.01 %**), confidence **0.946**; angles `[1.3508, 2.5745, 3.5938, 4.3923]°`, **0 backward steps**, **max jitter 0.00000°** |
| Test 11 — overscan + mirrored-blur guard | `req_zoom = 1.0908×`; `src_hgrad = 0.165` → `overscan = 0.166`, `mirrored = 0.244` |
| Test 12 — lead-buffer control law | `calib_err = 0.00%`, `locked = 1`; `max_backward_jump = 0.0390°`; onset **16.7 ms**; `max_overscan = 1.0464×`; `rest_warp = 0.0000°` |
| Test 13 — 3rd-person fg lock + 2px feather @ 1080p | GPU **0.150 ms**; `fg_interior_mismatches = 0`; `fg_boundary_pixels = 1356`, `feathered = 1356`; `bg_char_leaks = 0`; `bg_PSNR = 46.99 dB` |
| Test 14 — coupled x10 extrapolation (30→300 FPS, 3.333 ms/subframe) | `steady_residual = 0.00000°`; `stop_overshoot = 0.01275°`; `reversal_latency = 3.333 ms`; `max_rev_err = 0.02957°`; `ctx_ring_err = 0.00000°`; `ctx_mouse_err = 0.00000°`; GPU residual+fg_lock **0.134 ms**; `interior_mismatches = 0/102896`; `bg_leaks = 0`; `bg_changed = 1,623,476` |
| Test 15 — auto FG-lock depth detection | Scene A: cutoff **2.4985 m** (`suggested_ndc = 0.039062`, `depth_m = 2.4985`); Scene B: cutoff **0.0000 m** (`suggested_ndc = 0.000000`, `depth_m = 0.0000`) |
| **Test 16 — v0.9 auto foreground-lock zero-shake warp @ 1080p** | `auto_cutoff = 2.4985 m`; GPU **0.238 ms**; `fg_interior_mismatches = 0/182,299`; `bg_char_leaks = 0`; `bg_PSNR = 57.57 dB` |

**`make bench` v0.9 (real captured run)** — `depth+3D warp pass = 0.0863 ms @ 1080p`

**Controlled 30 FPS workload** (budget 33.33 ms; measured 33.29 ms GPU/frame; 377 warp passes; 24 frames; CPU sim 0.50 ms; safety margin 1.50 ms)

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) | avg frame (ms) | ema GPU (ms) | ema CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OFF (3q) | 100.373 | 100.949 | 100.949 | 34.056 | 33.47 | 33.618 | 0.637 |
| ON | 34.603 | 35.098 | 35.192 | 34.449 | 37.57 | 33.831 | 0.634 |
| ON_PLUS_BOOST | 35.063 | 35.333 | 35.755 | 34.531 | 39.36 | 33.946 | 0.632 |
| ULTRA_LOW_LAT | 34.689 | 35.146 | 35.182 | 34.580 | 38.71 | 33.888 | 0.630 |

**Controlled 60 FPS workload** (budget 16.67 ms; measured 16.69 ms GPU/frame; 189 warp passes; 36 frames; CPU sim 0.50 ms; safety margin 1.50 ms)

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) | avg frame (ms) | ema GPU (ms) | ema CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OFF (3q) | 50.906 | 51.115 | 51.151 | 17.674 | 17.00 | 16.969 | 0.571 |
| ON | 17.734 | 19.075 | 19.568 | 17.649 | 19.69 | 16.996 | 0.566 |
| ON_PLUS_BOOST | 17.727 | 18.715 | 18.852 | 17.654 | 20.38 | 17.038 | 0.573 |
| ULTRA_LOW_LAT | 17.736 | 18.201 | 18.240 | 17.600 | 20.02 | 16.991 | 0.568 |

**30 FPS → 300 FPS (`x10`) Zero-Holdback Extrapolation + Reflex 1+2**

| Metric | Result |
|---|---|
| real frames / extrapolated subframes | 3 real frames, 27 subframes @ 3.333 ms/subframe |
| subframe interval avg (min / max) | **3.342 ms** (2.963 / 3.709 ms) |
| GPU/warp median (max) | **0.094 ms** (0.097 ms) |
| steady-turn residual | **0.00000°** |
| sudden-stop overshoot | **0.01275°** |
| hard-reversal response | **3.333 ms** (1 subframe) |
| max overscan | **1.0261×** |
| input-to-display slot vs 30 FPS holdback | **3.333 ms** vs **33.33 ms** |
| paced real frames | 3 |

**Observations**

- A single `auto_foreground_lock = true` flag removes all manual depth tuning: the encoder decoded the MV estimator's `2.4985 m` cutoff from the `2.0 m / 20.0 m` Scene A and achieved **0** character interior mismatches, **0** background character leaks, and **57.57 dB** background PSNR at **0.238 ms** GPU.
- The `half3` OOB blur and UI compositing intermediates keep the mirrored-blur hgrad guard healthy (`0.244` vs `0.165` source) and preserve bit-exact opaque HUD output (`0` mismatches across all cadences) while keeping warp cost comfortably below 0.20 ms at 1080p.
- The coupled `x10` bench run reproduced the v0.8 accuracy envelope exactly (`0.00000°` steady residual, `0.01275°` stop overshoot, `3.333 ms` reversal response, `1.0261×` max overscan) at **0.094 ms** median GPU per residual warp and **3.342 ms** average subframe cadence.
- All 16 GPU tests pass with 0 warnings/errors under `-Wall -Wextra -Werror`; the dylib remains universal (`x86_64 arm64`).

---

## v1.0.0 — MV+Depth Character-Only Foreground Lock, Temporal Auto-FG Smoothing & Idle Overscan Release (2026-12-16)

**Scope**

- **Version macros (`include/metal_reflex.h`):** added `METAL_REFLEX_VERSION_MAJOR 1`, `METAL_REFLEX_VERSION_MINOR 0`, `METAL_REFLEX_VERSION_PATCH 0`, `METAL_REFLEX_VERSION_STRING "1.0.0"`. All v0.1–v0.9 layouts/functions remain compatible; new fields are appended at the end of `MetalReflexWarpParams` (zero-init = legacy behaviour).
- **MV+Depth character-only foreground lock (`include/metal_reflex.h`, `src/metal_reflex.m`, `shaders/reflex_warp.metal`):**
  - Appended `mv_scale_x`, `mv_scale_y`, `fg_static_mv_max_px` (`<= 0` auto-derives `clamp(0.30 * expected_bg_mv_px, 2.5f, 12.0f)` from requested/observed camera rotation).
  - Added `metal_reflex_encode_frame_warp_mv(ctx, cb, color_in, depth_in, mv_in, ui_in, color_out, params)`; `metal_reflex_encode_frame_warp_ex()` forwards directly with `mv_in = NULL` (zero code duplication, legacy depth-only path preserved).
  - Extended `ReflexWarpUniforms` to **80 bytes** with `_Static_assert` in Objective-C and `static_assert` in MSL 3.2 (`has_mv`, `mv_scale_x`, `mv_scale_y`, `fg_static_mv_max_px`); binds optional motion vectors at texture index 4 with a 1×1 `RG32Float` dummy fallback.
  - Added `reflex_is_fg_locked(q, ddims, depth_in, mv_in, u)`: requires `zq <= fg_lock_depth_m` and, when `has_mv != 0`, nearest-sampled `length(mv_uv * vec2(width, height)) <= fg_static_mv_max_px`. Used for 3×3 coverage feathering, boundary colour gather, and background disocclusion rejection/recovery so near moving road/ground pixels stay unlocked and are never falsely rejected as character leaks.
- **Temporal EMA smoothing of `auto_fg` (`src/metal_reflex.m`):** asymmetric smoothing of `suggested_fg_lock_ndc` — immediate snap from `0` to first cluster, `alpha = 0.18` EMA while a cluster is tracked (removes frame-to-frame cutoff jitter), immediate reset to `0` on an empty scene (preserves Test 15 Scene A/B). `metal_reflex_get_suggested_fg_lock_depth()` consumes the same smoothed suggestion.
- **Idle overscan release to `1.0000×` (`src/metal_reflex.m`):** in `metal_reflex_compute_lead_warp()`, after filtered yaw/pitch stay below `0.00015 rad` for `>= 0.25 s`, `current_overscan_zoom` slews monotonically down at `0.25 / s` to exact `1.0000×` (`1.0464× -> 1.0000×` in about `0.18 s` once rest is detected); active attack remains `0.04 / s` and Test 12 remains green.
- **Test 17 (`tests/test_reflex_gpu.m`):** `1920×1080` continuous sloped road plane (`z = 1.8 m` bottom to `30 m` horizon) with textured asphalt, continuous white painted lane lines crossing `z = 4.0 m`, exact rotational motion vectors for `delta_yaw = 1.5°`, and a screen-anchored central character at `z = 2.4 m` with `mv = (0, 0)`. Runs both the depth-only baseline (`mv_in = NULL`) and MV+Depth char-only lock at `fg_lock_depth_m = 4.0 m`; asserts zero character interior mismatches, road transition band (`z ∈ [2, 6] m`) PSNR `>= 48 dB`, zero character-to-background leaks, GPU pass `<= 0.35 ms`, plus idle overscan release `<= 1.0005×` after `1.0 s` zero input.
- **Documentation:** added `docs/ADR/ADR-007-v1-mv-depth-character-lock-and-idle-zoom-release.md`; refreshed `README.md`, `docs/ARCHITECTURE.md`, `docs/INTEGRATION.md`, and this chronicle to v1.0.0.
- **Bench banner:** `tools/reflex_bench.m` now reports `v1.0`.

**`make clean && make test` — Apple M4 Max (strict, real final-run capture)**

| Check | Real result |
|---|---|
| Build | `-Wall -Wextra -Werror`, **0 warnings / 0 errors** |
| Universal dylib | `lipo -info build/libmetal_reflex.dylib` → **x86_64 arm64** |
| Rotational warp @ 1080p | GPU **0.059 ms** avg (max 0.060 ms); **22.97 → 57.21 dB** (+34.24 dB) |
| Depth+UI 3D warp @ 1080p | GPU **0.189 ms**; world **56.72 dB** (unwarped 11.44 dB, +45.28 dB); UI opaque **110,304**, mismatches **0**; world pixels changed **1,963,296** |
| Reflex 1 pacing | naive_3q **3.53 ms** → reflex_1q **1.10 ms**; saved **2.43 ms** (**68.7 %** reduction) |
| Reflex 1 stats | `ema_cpu=0.014`, `p90_cpu=0.017`; `ema_gpu=0.901`, `p90_gpu=0.982`; `in→submit=0.014`, `submit→gpu_done=1.054`, `in→gpu_done=1.068 ms`; `paced=12`, `warped=602` |
| `target_fps=120` cap sanity | avg **9.306 ms** (target 8.333 ms; min 8.333, max 11.206; span 102.36 ms); `p90_cpu=0.200 ms` |
| Mode OFF | p50 **6.589 ms**, p95 **7.030 ms**, p99 **7.071 ms**, min **2.858 ms** (`ema_gpu=2.205`, `p90_gpu=2.233`, `ema_cpu=0.384`) |
| Mode ON | p50 **3.906 ms**, p95 **4.078 ms**, p99 **4.177 ms**, min **2.876 ms** (`ema_gpu=2.222`, `p90_gpu=2.273`, `ema_cpu=0.448`) |
| Mode ON_PLUS_BOOST | p50 **2.954 ms**, p95 **3.125 ms**, p99 **3.185 ms**, min **2.774 ms** (`ema_gpu=2.287`, `p90_gpu=2.302`, `ema_cpu=0.504`) |
| Mode ULTRA_LOW_LATENCY | p50 **2.808 ms**, p95 **2.899 ms**, p99 **3.246 ms**, min **2.749 ms** (`ema_gpu=2.228`, `p90_gpu=2.251`, `ema_cpu=0.430`) |
| Mode summary | OFF→ON saved p50 **2.683 ms**, p95 **2.952 ms**, p99 **2.894 ms**; ON→BOOST p50 delta **0.952 ms**; ON→ULTRA p50 delta **1.097 ms** |
| MFG residual warp @ t=0.50 | unwarped **23.32 dB** → warped **56.47 dB** (+33.15 dB) |
| Foreground-protected warp @ 1080p | GPU **0.092 ms**; background **1,899,322**, colour leaks **27**; foreground interior PSNR **99.00 dB** (full 24.40 dB); disoccluded samples **58,878**, silhouette PSNR **33.42 dB** |
| Test 8 — MFG + Reflex 2 x4 cadence (30 → 120 FPS) | real-frame interval avg **33.94 ms** (target 33.33; min 33.33, max 34.96); 21 warps; UI opaque **110,304**, mismatches **0**; GPU/warp **t=0.25: 0.101 ms**, **t=0.50: 0.101 ms**, **t=0.75: 0.104 ms** (max 0.105 ms); PSNR **t=0.25: 55.48 dB**, **t=0.50: 54.93 dB**, **t=0.75: 55.40 dB** |
| Test 9 — MV camera estimator @ 1080p | GPU median **0.0223 ms** (32×18 grid), yaw **2.500°** (true 2.500°, err **0.00 %**), pitch **-1.500°** (true -1.500°, err **0.00 %**); async `ok`, err **0.00 % / 0.00 %** |
| Test 10 — online gain calibration + continuous warp | learned yaw **-2.4010** (true -2.40, err **0.04 %**), pitch **1.6002** (true 1.60, err **0.01 %**), confidence **0.946**; angles `[1.3508, 2.5745, 3.5938, 4.3923]°`, **0 backward steps**, **max jitter 0.00000°** |
| Test 11 — overscan + mirrored-blur guard | `req_zoom = 1.0908×`; `src_hgrad = 0.165` → `overscan = 0.166`, `mirrored = 0.244` |
| Test 12 — lead-buffer control law | `calib_err = 0.00%`, `locked = 1`; `max_backward_jump = 0.0390°`; onset **16.7 ms**; `max_overscan = 1.0200×`; `rest_warp = 0.0000°` |
| Test 13 — 3rd-person fg lock + 2px feather @ 1080p | GPU **0.243 ms**; `fg_interior_mismatches = 0`; `fg_boundary_pixels = 1356`, `feathered = 1356`; `bg_char_leaks = 0`; `bg_PSNR = 46.99 dB` |
| Test 14 — coupled x10 extrapolation (30→300 FPS, 3.333 ms/subframe) | `steady_residual = 0.00000°`; `stop_overshoot = 0.01275°`; `reversal_latency = 3.333 ms`; `max_rev_err = 0.02957°`; `ctx_ring_err = 0.00000°`; `ctx_mouse_err = 0.00000°`; GPU residual+fg_lock **0.223 ms**; `interior_mismatches = 0/106320`; `bg_leaks = 0`; `bg_changed = 1,618,417` |
| Test 15 — auto FG-lock depth detection | Scene A: cutoff **2.4985 m** (`suggested_ndc = 0.039062`, `depth_m = 2.4985`); Scene B: cutoff **0.0000 m** (`suggested_ndc = 0.000000`, `depth_m = 0.0000`) |
| Test 16 — v0.9 auto foreground-lock zero-shake warp @ 1080p | `auto_cutoff = 2.4985 m`; GPU **0.207 ms**; `fg_interior_mismatches = 0/182,299`; `bg_char_leaks = 0`; `bg_PSNR = 57.57 dB` |
| **Test 17 — v1.0 MV+Depth character-only lock (sloped road) @ 1080p** | GPU median **0.232 ms** (max **0.233 ms**); depth-only road PSNR **20.93 dB** → MV+Depth **58.26 dB**; `band_px = 470,918`; `char_interior_mismatches = 0/134,848`; `char_to_bg_leaks = 0` |
| **Test 17b — v1.0 idle overscan release** | peak **1.0464×** → after `1.0 s` zero input **1.0000×** (stats **1.0000×**, monotonic) |

**`make bench` v1.0 (strict, real captured run)** — `depth+3D warp pass = 0.0819 ms @ 1080p`

**Controlled 30 FPS workload** (budget 33.33 ms; measured 33.43 ms GPU/frame; 379 warp passes; 24 frames; CPU sim 0.50 ms; safety margin 1.50 ms)

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) | avg frame (ms) | ema GPU (ms) | ema CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OFF (3q) | 100.753 | 101.079 | 101.151 | 34.268 | 33.63 | 33.624 | 0.640 |
| ON | 34.881 | 35.038 | 36.234 | 34.455 | 38.58 | 33.856 | 0.655 |
| ON_PLUS_BOOST | 35.319 | 35.910 | 35.931 | 34.628 | 39.07 | 33.826 | 1.226 |
| ULTRA_LOW_LAT | 35.391 | 35.853 | 35.943 | 34.989 | 39.14 | 33.937 | 1.098 |

**Controlled 60 FPS workload** (budget 16.67 ms; measured 16.64 ms GPU/frame; 189 warp passes; 36 frames; CPU sim 0.50 ms; safety margin 1.50 ms)

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | min (ms) | avg frame (ms) | ema GPU (ms) | ema CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OFF (3q) | 50.478 | 50.685 | 50.698 | 18.071 | 16.89 | 16.823 | 0.885 |
| ON | 18.379 | 19.952 | 20.048 | 17.780 | 19.37 | 16.923 | 0.813 |
| ON_PLUS_BOOST | 18.090 | 19.134 | 19.890 | 17.864 | 20.28 | 16.856 | 0.860 |
| ULTRA_LOW_LAT | 18.129 | 18.538 | 19.407 | 17.776 | 20.81 | 16.907 | 0.878 |

**30 FPS → 300 FPS (`x10`) Zero-Holdback Extrapolation + Reflex 1+2**

| Metric | Result |
|---|---|
| real frames / extrapolated subframes | 3 real frames, 27 subframes @ 3.333 ms/subframe |
| subframe interval avg (min / max) | **3.341 ms** (3.132 / 3.683 ms) |
| GPU/warp median (max) | **0.093 ms** (0.106 ms) |
| steady-turn residual | **0.00000°** |
| sudden-stop overshoot | **0.01275°** |
| hard-reversal response | **3.333 ms** (1 subframe) |
| max overscan | **1.0261×** |
| input-to-display slot vs 30 FPS holdback | **3.333 ms** vs **33.33 ms** |
| paced real frames | 3 |

**Observations**

- MV+Depth character-only locking removes the v0.9 ground-plane tear completely: on the sloped-road Test 17 scene the road transition band PSNR jumped from **20.93 dB** (depth-only) to **58.26 dB**, while the anchored character stayed bit-exact (`0 / 134,848` interior mismatches) and leaked zero pixels (`0` leaks) at **0.232 ms** GPU median.
- The asymmetric temporal EMA stabilizes `auto_fg` (immediate Scene A `2.4985 m` snap, `alpha = 0.18` while tracked, immediate Scene B `0.0 m` reset), and idle overscan release drops the steady envelope from **1.0464×** to **1.0000×** after `1.0 s` at rest without regressing Test 12 (`0.0390°` max backward jump, `16.7 ms` onset, `0.0000°` rest warp).
- All 17 GPU tests pass with 0 warnings/errors under `-Wall -Wextra -Werror`; the dylib remains universal (`x86_64 arm64`).


---

## 2026-12-16 — v1.1.0: Cooperative `18×18` SRAM FG-Lock Tile & Pure-Rotation Fast Path (2.4×–4.5× Faster Warp)

**Changes**

1. **Version bump:** `1.1.0` (`METAL_REFLEX_VERSION_MINOR 1`, `"1.1.0"`), public C ABI unchanged.
2. **Host-precomputed uniforms (`128 B`, 16-byte aligned):** precomputes `cos/sin` yaw & pitch, `inv_tan_x/y`, exact raw-NDC foreground cutoff `fg_lock_ndc`, `fg_static_mv_max_px_sq`, and `has_translation` on CPU; dispatches full `16×16` threadgroups.
3. **Zero-division / zero-sqrt `reflex_is_fg_locked_fast` + `18×18` SRAM tile (`tg_fg[18][18]`):** evaluates foreground lock ~1.27× per thread (7× fewer global depth/MV reads), skips the 3×3 loop entirely on background-only tiles (`tg_any_fg == 0`) and takes the direct anchor fast path on deep character interiors (`tg_all_fg == 1`).
4. **Pure-rotation fast path (`has_translation == 0`):** skips the no-op translation fixed-point solver, 3×3 depth gradient, and 3×3 parallax hypothesis search while preserving the single raw-NDC foreground-footprint guard.
5. **Translation path optimization:** raw-NDC min/max flat-surface rejection and `half3` bilateral color gather; updated `tools/reflex_bench.m` banner to use `METAL_REFLEX_VERSION_STRING`.
6. **Docs:** added [ADR-008](ADR/ADR-008-sram-tiled-fg-lock-and-pure-rotation-fastpath.md) and updated `README.md`.

**Measurements (`make clean && make test && make bench`, STRICT — Apple M4 Max, 1080p, universal `x86_64 arm64`)**

- **ALL 17/17 GPU tests PASS** (0 warnings under `-Wall -Wextra -Werror`).
- **Test 17 (`MV+Depth Character-Only Lock`):** **`0.096 ms`** median (max `0.097 ms`, down from `0.232–0.431 ms`, **2.4×–4.5× faster**), road PSNR **`58.26 dB`** (vs `20.93 dB` depth-only), **`0/134,848`** character mismatches, **`0`** leaks.
- **Test 16 (`Auto FG-Lock`):** **`0.099 ms`** (down from `0.207–0.391 ms`), `0/182,299` mismatches, `57.57 dB` bg.
- **Test 15 (`Coupled x10 Residual + FG-Lock`):** **`0.093 ms`** (down from `0.223–0.382 ms`), `0/106,320` mismatches, `3.333 ms` reversal.
- **Test 14 (`3rd-Person FG-Lock + 2px Feather`):** **`0.104 ms`** (down from `0.243–0.397 ms`), `0` mismatches, `46.99 dB` bg.
- **`make bench` (`30 → 300 FPS x10`):** GPU/warp median **`0.038 ms`** (max `0.041 ms`, **2.45× faster** than `0.093 ms` — all 10 warps per real frame now cost `< 1 ms` total!).


---

## 2026-12-16 — v1.2.0: Early Opaque-UI Return, Division-Free 3D Depth Span, SIMD MV Estimator & Driving Scene Gate

**Changes**

1. **Version bump:** `1.2.0` (`METAL_REFLEX_VERSION_MINOR 2`, `"1.2.0"`), public C ABI unchanged.
2. **3D Depth+UI Warp speedup:** early opaque-UI return before ray/depth/color work, texel-reuse early-exit in the fixed-point translation solver, division-free raw-NDC 3×3 depth-span and consistency checks (zero depth decodes on flat interiors), host-precomputed depth coefficients, and `half3`/`half4` final compositing.
3. **SIMD MV camera estimator:** replaced 10-barrier scalar tree reductions with `simd_sum` + 18-slot threadgroup reduction (1 barrier per reduction) and host-passed `tan_half_fov_x/y`.
4. **New Test 18 (`3rd-Person High-Speed Driving Scene`):** 1080p anchored player car (`2.6 m`, `0 px/f`) + sloped road (`1.8 → 35 m`, `45 px/f`) + oncoming fast traffic (`3.0 m`, `70 px/f`).
5. **Docs:** added [ADR-009](ADR/ADR-009-early-ui-division-free-3d-simd-mv-and-driving-gate.md) and updated `README.md`.

**Measurements (`make clean && make test && make bench`, STRICT — Apple M4 Max, 1080p, universal `x86_64 arm64`)**

- **ALL 18/18 GPU tests PASS** (0 warnings under `-Wall -Wextra -Werror`).
- **Test 2 (`Depth+UI 3D Warp`):** **`0.129 ms`** (down from `0.190 ms`, **−32.1 %**), `56.73 dB`, `0/110,304` UI mismatches.
- **Test 9 (`MV Camera Estimator`):** **`0.0175 ms`** (down from `0.0225 ms`, **−22.2 %**), `0.00%` yaw/pitch error.
- **Test 18 (`Driving Scene`):** **`0.097 ms`** median (max `0.099 ms`), depth-only **`14.53 dB`** → MV+Depth **`57.69 dB`** (`+43.16 dB`), **`0/174,265`** player car mismatches, **`0`** leaks.
- **`make bench`:** `depth+3D warp pass = 0.0827 ms`, `x10` residual warp `0.041 ms` median.


---

## 2026-12-16 — v1.3.0: `MTLFunctionConstantValues` PSO Specialization (`0.018 ms` x10) & Online Nonlinear Gamepad Stick Curve

**Changes**

1. **Version bump:** `1.3.0` (`METAL_REFLEX_VERSION_MINOR 3`, `"1.3.0"`); appended optional trailing `learned_stick_gamma` and `learned_stick_deadzone` to `MetalReflexStats`.
2. **5-bit `MTLFunctionConstantValues` PSO specialization (`pso_warp_variants[32]`):** compile-time dead-code elimination for `FC_HAS_TRANSLATION`, `FC_HAS_DEPTH`, `FC_HAS_FG_LOCK`, `FC_HAS_MV`, `FC_HAS_UI`; pre-compiles hot variants `0, 6, 14, 19` at context creation and strips `tg_fg` SRAM/barriers when `FC_HAS_FG_LOCK == false`.
3. **Online nonlinear gamepad stick curve (`dz` + `gamma`):** 32-sample rolling fit over `dz ∈ {0.0, 0.05, 0.08, 0.10, 0.12}` and `gamma ∈ [1.0, 2.6]` (activated only when MSE drops `>= 25 %` over linear, preserving exact `1.0 / 0.0` on linear inputs), applied across observation, continuous warp, extrapolation residual warp, and lead warp.
4. **New Test 19 (`Online Nonlinear Stick Curve`):** verifies exact recovery of `gamma = 2.00, dz = 0.10, gain = -3.00` in 24 frames.
5. **Docs:** added [ADR-010](ADR/ADR-010-pso-specialization-and-nonlinear-stick-curve.md) and updated `README.md`.

**Measurements (`make clean && make test && make bench`, STRICT — Apple M4 Max, 1080p, universal `x86_64 arm64`)**

- **ALL 19/19 GPU tests PASS** (0 warnings under `-Wall -Wextra -Werror`).
- **`depth+3D warp pass` (`make bench`):** **`0.0641 ms`** (down from `0.0827 ms`, **−22.5 %**).
- **`30 → 300 FPS (x10)` residual warp median (`make bench`):** **`0.018 ms`** (max `0.020 ms`, **5.17× faster** than `v1.0.0`'s `0.093 ms` — all 10 warps/frame total `0.18 ms`!).
- **Test 19 (`Nonlinear Stick Curve`):** `learned gamma=2.0000, dz=0.1000, gain=-3.0000`; velocity error at `[0.35, 0.65, 0.95]` = **`[0.00%, 0.00%, 0.00%]`** vs `239.80%` linear error on fine aiming!

---

## 2026-12-16 — v1.4.0: Action-Warp (Steering Lean & Trigger Kick), Reactive 144–300 Hz Reticle (`FC_HAS_RETICLE`) & Input-Read Late-Latching Alignment

**Changes**

1. **Version bump:** `1.4.0` (`METAL_REFLEX_VERSION_MINOR 4`, `"1.4.0"`); appended optional trailing fields to `MetalReflexWarpParams` (`delta_roll_rad`, `enable_reticle_overlay`, `reticle_pulse`, `reticle_radius_px`) and `MetalReflexStats` (`ema_input_read_offset_ms`, `action_kicks_triggered`) preserving 100 % ABI compatibility.
2. **Action-Warp (`MetalReflexActionConfig`, `metal_reflex_set_action_config`, `metal_reflex_record_action`, `metal_reflex_apply_action_warp`):**
   - High-pass derivative steering/strafe anticipation (bounded micro-yaw & roll decaying smoothly to `0.000°` with zero permanent tilt).
   - Rising-edge trigger kick (micro-pitch recoil + FOV zoom pulse with cooldown and exponential decay) + roll-aware auto-overscan.
3. **6-bit PSO specialization (`FC_HAS_RETICLE`, `pso_warp_variants[64]`, `160 B` uniforms):**
   - Zero-cost dead-code elimination when reticle is disabled; sub-pixel anti-aliased dark-outlined reactive center reticle with `±20 px` early-out and trigger contraction/highlight when enabled.
4. **Reflex 1 input-read alignment (`metal_reflex_mark_input_read`):** measures `sim_start → input_read` EMA offset and aligns sleep wakeup when active.
5. **New Tests 20 & 21** + [ADR-011](ADR/ADR-011-action-warp-reactive-reticle-and-input-read-alignment.md) + `README.md`.

**Measurements (`make clean && make test && make bench`, STRICT — Apple M4 Max, 1080p, universal `x86_64 arm64`)**

- **ALL 21/21 GPU tests PASS** (0 warnings under `-Wall -Wextra -Werror`).
- **Test 20 (`Action-Warp + MV+Depth Lock`):** `steer0 = 0.3453° / 0.2467°` → `160 ms: 0.0020° / 0.0014°`; `kick = +0.1800° / +0.400% FOV` → `160 ms: 0.0006°`; **`0/134,848`** character mismatches, **`0`** leaks.
- **Test 21 (`Reactive Reticle + Input-Read Alignment`):** `off_bit_exact = 1`, `pulse_diffs = 136` strictly inside `±20 px` (`outside_diffs = 0/0`), `x10` reticle GPU median **`0.0203–0.0376 ms`**, `input_read_offset = 0.250 ms`.
- **`make bench`:** `depth+3D warp pass = 0.0630 ms`, `30 → 300 FPS (x10)` residual warp median **`0.019 ms`** (max `0.022 ms`).
