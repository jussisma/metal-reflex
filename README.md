# metal-reflex — Low-Latency Pacing (Reflex 1) & Late-Latch Camera Frame Warp (Reflex 2) for Apple Metal

Engine-agnostic, zero-dependency low-latency library for Apple Silicon / Intel Macs written in C11 / Objective-C / MSL 3.2.
Ships as a universal binary (`arm64 + x86_64`) with the MSL 3.2 warp shader embedded directly into `libmetal_reflex.dylib` (safe to `dlopen` from native ARM64 apps and Rosetta x86_64 bridges such as WinMac/MacBox).

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — Reflex 1 p90/boost/ultra pacing with `MTLSharedEvent`, Reflex 2 depth-aware 3D warp + foreground protection + HUD composition, MFG residual warp, v0.5 GPU MV camera estimator + online gain calibration + continuous late-latch warp.
- [ADR-001: p90 + EMA Low-Latency Pacing](docs/ADR/ADR-001-p90-low-latency-pacing.md) — why 3-in-flight queues add 60–70 ms at 30 FPS, why p90+EMA beats raw EMA, `OFF`/`ON`/`ON_PLUS_BOOST` semantics.
- [ADR-002: Foreground-Safe 3D Frame Warp](docs/ADR/ADR-002-foreground-safe-3d-frame-warp.md) — rotational vs depth-aware reprojection, silhouette smear prevention, bit-exact HUD preservation, residual warp over Multi-Frame Gen.
- [ADR-003: Online Camera-Gain & Continuous Warp](docs/ADR/ADR-003-online-camera-gain-and-continuous-warp.md) — GPU MV camera-motion estimator, deadzone/outlier-robust gain learning, timestamped live-input ring, strictly monotonic continuous warp, `ULTRA_LOW_LATENCY` mode.
- [Integration Guide](docs/INTEGRATION.md) — copy-pasteable C (`dlopen`), Objective-C (direct link), and Rust FFI examples, Wine/Metal bridge notes, pairing with `libmetal_mfg.dylib`, and the v0.5 live calibration loop.
- [Engineering Chronicle](docs/CHRONICLE.md) — dated v0.1 → v0.5 history with real M4 Max GPU timings, PSNR, calibration accuracy, and 30/60 FPS `make bench` latency tables.

## Two Decoupled Modules
1. **Reflex 1 (`metal_reflex_sleep` + `MTLSharedEvent` pacing):** caps in-flight GPU queue depth to 1 and adaptively sleeps right before input sampling (`XInput` / `GameController` / mouse) using both EMA and a 32-frame rolling **p90** estimate of CPU/GPU frame time so transient spikes don't cause under-sleep or micro-stutter. An optional `MetalReflexConfig.target_fps` cap (`0.0` = uncapped, e.g. `60.0`, `120.0`, `144.0`) is integrated into the same sleep so pacing and latency minimization happen in one place.
2. **Reflex 2 (`metal_reflex_encode_frame_warp` / `metal_reflex_encode_frame_warp_ex`, MSL 3.2):** late-latch camera reprojection warp + directional border disocclusion fill executed right before `present` (compatible with both real frames and `metal-mfg` generated frames).
   - Pure rotational warp (`metal_reflex_encode_frame_warp`, or `_ex` with `depth_in == NULL`).
   - Optional depth-aware 3D rotational + translational warp (`depth_in` in `R32Float`, forward or reversed-Z, `near_plane`/`far_plane`, `delta_pos[3]`).
   - Optional crisp 1:1 `ui_tex` overlay composited **after** the world warp so reticles, HUD and minimaps stay bit-exact at their screen coordinates.

## v0.3 Modes, Latency Percentiles & Foreground-Protected Warp
- **Modes:** `MetalReflexMode` (`METAL_REFLEX_MODE_OFF`, `METAL_REFLEX_MODE_ON`, `METAL_REFLEX_MODE_ON_PLUS_BOOST`) selected via `metal_reflex_set_mode()` (defaults to `ON`). `ON_PLUS_BOOST` starts with a tighter safety margin and dynamically tightens it further during rapid input/frame bursts, then relaxes when cadence settles.
- **Latency percentiles:** `MetalReflexStats` adds rolling `p50_latency_ms`, `p95_latency_ms`, `p99_latency_ms`, and `min_latency_ms` over a 128-frame input-to-photon window. `metal_reflex_reset_latency_stats()` clears the rolling samples while keeping adaptive CPU/GPU estimates warm.
- **Foreground-protected 3D warp:** `shaders/reflex_warp.metal` now uses a 3x3 depth-gradient silhouette detector, nearest-consistent 3x3 depth-hypothesis resolution, depth-similarity bilateral colour gathering, and bilateral edge-aware border/disocclusion fill so foreground objects don't smear across background disocclusions during fast camera turns.
- **MFG residual warp:** `metal_reflex_compute_mfg_residual_warp()` computes the exact `MetalReflexWarpParams` for an MFG-generated frame from its interpolation factor `t` and the latest camera delta/angular velocity since the last real frame (`residual = (1 - t) * delta`), ready for `metal_reflex_encode_frame_warp()` / `_ex()` right before `present`.
- **Stats (v0.2 retained):** `MetalReflexStats` also exposes `ema_cpu_sim_ms`, `p90_cpu_sim_ms`, `ema_gpu_ms`, `p90_gpu_ms`, `last_sleep_ms`, `last_input_to_submit_ms`, `last_submit_to_gpu_done_ms`, `last_input_to_gpu_done_ms`, `frames_paced`, and `frames_warped`.

## v0.4 Verification & Traceability
- Added full engineering traceability docs in [`docs/`](docs/): architecture, ADR-001, ADR-002, integration guide, and chronicle.
- Added GPU Test 8 in `tests/test_reflex_gpu.m`: full **30 FPS → 120 FPS (`x4`) cadence** where Reflex 1 paces real frames and `metal_reflex_compute_mfg_residual_warp()` + `metal_reflex_encode_frame_warp_ex()` warp intermediate frames at `t = 0.25, 0.50, 0.75` with latest camera input, depth, and crisp HUD overlay. Verified **0 HUD mismatches** and **<0.25 ms median GPU per warp**.
- Clean `-Wall -Wextra -Werror` build, universal `x86_64 arm64` dylib, headless GPU tests run in ~1.4 s.

## v0.5 Online Camera-Gain Auto-Calibrator, Continuous Warp & Ultra-Low-Latency
- **GPU camera-motion estimator (`reflex_estimate_camera_mv`):** a 32×18 (576-sample) 576-thread MSL 3.2 compute kernel samples the engine's motion-vector texture (`RG32Float`, `previous_uv - current_uv`), rejects near-foreground depth via a threadgroup histogram median when depth is supplied, and computes trimmed-mean background UV shift `(mean_du, mean_dv)` plus FOV-exact per-sample `(yaw, pitch)`. Measured **0.018–0.033 ms** median GPU at 1080p (0.0325 ms final capture) with **0.00 %** rotation error behind a near foreground occluder (`<0.05 ms` target, `<0.10 ms` test limit).
- **Non-blocking live observation:** `metal_reflex_observe_mv_async()` encodes into the frame command buffer with an 8-slot shared readback ring; `metal_reflex_poll_observed_camera()` returns completed measurements without stalling the render thread. `metal_reflex_measure_camera_from_mv()` is the synchronous convenience helper for tests/tools.
- **Online gain auto-calibration:** `metal_reflex_feed_camera_observation()` learns signed `learned_gain_yaw` / `learned_gain_pitch` (rad/s per unit input) with damped EMA, input deadzone, angular-velocity coherence bounds, and innovation gating (ignores menus, camera cuts, outliers). `camera_gain_confidence` in `[0,1]` is exposed in `MetalReflexStats`; warps stay exactly zero until calibrated.
- **Strictly continuous late-latch warp:** `metal_reflex_record_live_input()` maintains a 512-entry timestamped high-frequency input ring (250–1000 Hz); `metal_reflex_compute_continuous_warp()` integrates learned angular velocity over `[frame_render_time_s, present_time_s]`, scales by confidence, and smoothly saturates with `tanh` at `±3.5°`. Works identically for intermediate frames (`t=0.25/0.50/0.75`) and the real frame (`t=1.0`) with **0 backward steps** and **0.00000° max jitter** in the 20-frame inverted-X / `-2.4 rad/s` yaw / `+1.6 rad/s` pitch test.
- **`METAL_REFLEX_MODE_ULTRA_LOW_LATENCY = 3`:** forces `max_frames_in_flight = 1`, tightens the safety margin to `0.35 ms` (toward `0.18 ms` during bursts), and uses aggressive `max(EMA, p90)` pacing. In the mode trial p50 drops from **3.439 ms** (`ON`) to **2.224 ms**.

## Build, GPU Verification & Benchmark
```sh
make clean && make test
make bench
lipo -info build/libmetal_reflex.dylib
```
The build embeds `shaders/reflex_warp.metal` into `build/reflex_shader_embed.h`, compiles `build/libmetal_reflex.dylib` for both `arm64` and `x86_64`, and runs the headless GPU verification suite with `-Wall -Wextra -Werror` (no GUI windows, ~1.2 s runtime). It covers all v0.1–v0.4 tests plus Test 9 (GPU MV camera estimator accuracy/timing/async) and Test 10 (20-frame online calibration + strictly monotonic zero-jitter continuous warp). `make bench` builds and runs `tools/reflex_bench.m`, comparing `OFF` (3-in-flight queue), `ON`, `ON_PLUS_BOOST`, and `ULTRA_LOW_LATENCY` input-to-photon latency percentiles under controlled 30 FPS / 60 FPS synthetic 1080p GPU workloads.
