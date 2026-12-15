# metal-reflex — Low-Latency Pacing (Reflex 1) & Late-Latch Camera Frame Warp (Reflex 2) for Apple Metal

Engine-agnostic, zero-dependency low-latency library for Apple Silicon / Intel Macs written in C11 / Objective-C / MSL 3.2.
Ships as a universal binary (`arm64 + x86_64`) with the MSL 3.2 warp shader embedded directly into `libmetal_reflex.dylib` (safe to `dlopen` from native ARM64 apps and Rosetta x86_64 bridges such as WinMac/MacBox).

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

## Build, GPU Verification & Benchmark
```sh
make clean && make test
make bench
lipo -info build/libmetal_reflex.dylib
```
The build embeds `shaders/reflex_warp.metal` into `build/reflex_shader_embed.h`, compiles `build/libmetal_reflex.dylib` for both `arm64` and `x86_64`, and runs the headless GPU verification suite with `-Wall -Wextra -Werror` (no GUI windows). `make bench` builds and runs `tools/reflex_bench.m`, comparing `OFF` (3-in-flight queue), `ON`, and `ON_PLUS_BOOST` input-to-photon latency percentiles under controlled 30 FPS / 60 FPS synthetic 1080p GPU workloads.
