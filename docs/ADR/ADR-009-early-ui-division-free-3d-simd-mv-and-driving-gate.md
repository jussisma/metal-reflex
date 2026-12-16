# ADR-009: Early Opaque-UI Return, Division-Free 3D Depth Span, SIMD MV Estimator & Driving Scene Gate (v1.2.0)

- **Status:** Accepted & Implemented (`v1.2.0`)
- **Date:** 2026-12-16
- **Related:** `ADR-002`, `ADR-007`, `ADR-008`

## Context

`v1.1.0` brought pure-rotation `MV+Depth` character-locked warps down to `0.096 ms` @ 1080p,
leaving three remaining hot spots:
1. The translational 3D `Depth+UI` warp path (`delta_pos != 0`, Test 2) ran at `0.190 ms`
   because opaque HUD/UI pixels were only checked at the very end of the kernel and flat
   interiors ran 8+ `reflex_decode_depth` divisions inside the 3×3 depth-gradient check.
2. `reflex_estimate_camera_mv` used 10-barrier scalar tree reductions across 576 threads
   and recomputed `tan(fov_y / 2)` per thread (`0.0225 ms`).
3. No automated GPU regression existed for high-speed 3rd-person driving where BOTH the
   near sloped road (`45 px/frame`) AND fast oncoming traffic (`70 px/frame` at `z = 3.0 m`,
   inside the `4.0 m` depth cutoff!) must warp continuously while the player's own vehicle
   (`z = 2.6 m`, `mv = 0`) stays bit-exact screen-anchored.

## Decision

1. **Early opaque-UI return:** after the threadgroup barrier, opaque HUD pixels
   (`ui.a >= 0.999999`) write directly and return immediately before ray rotation,
   fixed-point depth solving, or color sampling.
2. **Division-free 3D translational depth path:**
   - Precompute linear depth denominator terms on CPU; cache raw depth in the fixed-point
     translation loop and exit early whenever two iterations land on the same depth texel.
   - Evaluate the 3×3 depth-gradient span (cardinal taps first) and depth-consistency guard
     using division-free exact raw-NDC comparisons; flat interiors perform zero depth decodes.
   - Use `half3`/`half4` final blending and UI compositing.
3. **SIMD-accelerated MV camera estimator:** replaced 10-barrier scalar tree reductions
   with `simd_sum` + an 18-slot threadgroup reduction (1 barrier per reduction) and
   host-passed `tan_half_fov_x/y`.
4. **New Test 18 (`3rd-Person High-Speed Driving Scene`):** 1080p reversed-Z scene with
   anchored player vehicle (`z = 2.6 m`, `mv = 0`), sloped road (`1.8 → 35 m`, `45 px/frame`),
   and fast oncoming traffic (`z = 3.0 m`, `70 px/frame`).

## Verified Results (`v1.2.0`, strict `make clean && make test && make bench`, Apple M4 Max, 1080p)

- **ALL 18/18 strict GPU tests PASS** (0 warnings under `-Wall -Wextra -Werror`, universal `x86_64 arm64`).
- **Test 2 (`Depth+UI 3D Warp`):** `0.190 ms → 0.129 ms` (**−32.1 %**), `world_PSNR = 56.73 dB`, `0/110,304` UI mismatches.
- **Test 9 (`MV Camera Estimator`):** `0.0225 ms → 0.0175 ms` (**−22.2 %**), `0.00%` yaw/pitch error.
- **Test 18 (`Driving Scene: Car Lock + Sloped Road + Oncoming Traffic`):**
  - GPU median: **`0.097 ms`** (max `0.099 ms`)
  - Near road + oncoming traffic PSNR: depth-only **`14.53 dB`** → MV+Depth **`57.69 dB`** (**`+43.16 dB`**)
  - Player vehicle interior: **`0 / 174,265`** mismatches, **`0`** leaks.
- **`make bench`:** `depth+3D warp pass = 0.0827 ms @ 1080p`, `x10` residual warp `0.041 ms` median.
