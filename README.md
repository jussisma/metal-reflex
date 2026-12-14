# metal-reflex — Low-Latency Pacing (Reflex 1) & Late-Latch Camera Frame Warp (Reflex 2) for Apple Metal

Engine-agnostic, zero-dependency low-latency library for Apple Silicon / Intel Macs written in C11 / Objective-C / MSL 3.2.
Ships as a universal binary (`arm64 + x86_64`) with the MSL 3.2 warp shader embedded directly into `libmetal_reflex.dylib` (safe to `dlopen` from native ARM64 apps and Rosetta x86_64 bridges such as WinMac/MacBox).

## Two Decoupled Modules
1. **Reflex 1 (`metal_reflex_sleep` + `MTLSharedEvent` pacing):** caps in-flight GPU queue depth to 1 and adaptively sleeps right before input sampling (`XInput` / `GameController` / mouse) using both EMA and a 32-frame rolling **p90** estimate of CPU/GPU frame time so transient spikes don't cause under-sleep or micro-stutter. An optional `MetalReflexConfig.target_fps` cap (`0.0` = uncapped, e.g. `60.0`, `120.0`, `144.0`) is integrated into the same sleep so pacing and latency minimization happen in one place.
2. **Reflex 2 (`metal_reflex_encode_frame_warp` / `metal_reflex_encode_frame_warp_ex`, MSL 3.2):** late-latch camera reprojection warp + directional border disocclusion fill executed right before `present` (compatible with both real frames and `metal-mfg` generated frames).
   - Pure rotational warp (`metal_reflex_encode_frame_warp`, or `_ex` with `depth_in == NULL`).
   - Optional depth-aware 3D rotational + translational warp (`depth_in` in `R32Float`, forward or reversed-Z, `near_plane`/`far_plane`, `delta_pos[3]`).
   - Optional crisp 1:1 `ui_tex` overlay composited **after** the world warp so reticles, HUD and minimaps stay bit-exact at their screen coordinates.

## v0.2 Stats
`MetalReflexStats` exposes `ema_cpu_sim_ms`, `p90_cpu_sim_ms`, `ema_gpu_ms`, `p90_gpu_ms`, `last_sleep_ms`, `last_input_to_submit_ms`, `last_submit_to_gpu_done_ms`, `last_input_to_gpu_done_ms`, `frames_paced`, and `frames_warped`.

## Build & GPU Verification
```sh
make clean && make test
lipo -info build/libmetal_reflex.dylib
```
The build embeds `shaders/reflex_warp.metal` into `build/reflex_shader_embed.h`, compiles `build/libmetal_reflex.dylib` for both `arm64` and `x86_64`, and runs the headless GPU verification suite with `-Wall -Wextra -Werror` (no GUI windows).
