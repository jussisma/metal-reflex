# ADR-010: `MTLFunctionConstantValues` PSO Specialization & Online Nonlinear Gamepad Stick Curve (v1.3.0)

- **Status:** Accepted & Implemented (`v1.3.0`)
- **Date:** 2026-12-16
- **Related:** `ADR-003`, `ADR-008`, `ADR-009`

## Context

1. Even after `v1.2.0`'s runtime fast paths, `reflex_frame_warp` remained a single monolithic
   MSL compute kernel containing the 3D translation solver, 3×3 bilateral silhouette gather,
   `18×18` threadgroup SRAM tile (`tg_fg`), `mv_in` lookups, and UI overlay. Because the
   Metal compiler must reserve VGPRs and threadgroup barriers for the worst-case live path,
   lightweight pure-rotation `x10` warps still paid register pressure and barrier overhead.
2. Console / third-person games apply a nonlinear response curve to analog sticks
   (`sign(x) · pow(clamp((|x| - dz) / (1 - dz), 0, 1), gamma)`, typically `dz ≈ 0.08–0.12`,
   `gamma ≈ 1.8–2.2`). A linear gain model `omega = gain · x` over-predicts fine aiming at
   35% stick deflection by **~240 %**, introducing micro-corrections during Reflex 2 warps.

## Decision

1. **5-bit `MTLFunctionConstantValues` PSO specialization (`pso_warp_variants[32]`):**
   - Added compile-time constants `FC_HAS_TRANSLATION`, `FC_HAS_DEPTH`, `FC_HAS_FG_LOCK`,
     `FC_HAS_MV`, and `FC_HAS_UI`.
   - When a feature is `false`, the Metal compiler dead-code-eliminates the entire branch
     (including stripping `tg_fg[18][18]` and its `threadgroup_barrier` when `FC_HAS_FG_LOCK == false`).
   - Pre-compile the 4 hottest variants (`0`, `6`, `14`, `19`) in `metal_reflex_create`
     (zero first-frame compile hitch), lazy-compile any other combination under the context
     mutex, and release all variants in `metal_reflex_destroy`.
2. **Online nonlinear gamepad stick curve (`deadzone` + `gamma`):**
   - Maintain a 32-sample rolling `(abs_stick, abs_omega)` observation ring inside
     `metal_reflex_feed_camera_observation()`.
   - When both mid-deflection (`[0.20, 0.55]`) and high-deflection (`[0.70, 1.00]`) samples
     are present, fit `(dz, gamma)` across `dz ∈ {0.0, 0.05, 0.08, 0.10, 0.12}` and
     `gamma ∈ [1.0, 2.6]`, accepting the nonlinear curve only when relative MSE drops by
     `>= 25 %` over linear (keeping linear inputs at exact `gamma = 1.0, dz = 0.0`).
   - Apply `reflex_shape_stick()` consistently across observation ingestion, continuous
     warp, extrapolation residual warp, and lead warp; expose optional trailing
     `learned_stick_gamma` and `learned_stick_deadzone` in `MetalReflexStats`.
3. **New Test 19 (`Online Nonlinear Gamepad Stick Curve`):** 24-frame console-style stick
   calibration test (`gamma = 2.0`, `dz = 0.10`, `gain = -3.0`), verifying `< 8 %` error
   across `0.35 / 0.65 / 0.95` deflections and `> 3×` improvement over linear fine aiming.

## Verified Results (`v1.3.0`, strict `make clean && make test && make bench`, Apple M4 Max, 1080p)

- **ALL 19/19 strict GPU tests PASS** (0 warnings under `-Wall -Wextra -Werror`, universal `x86_64 arm64`).
- **`make bench` `depth+3D warp pass`:** `0.0827 ms → 0.0641 ms` (**−22.5 %**).
- **`make bench` `30 → 300 FPS (x10)` residual warp median:** `0.041 ms → 0.018 ms` (max `0.020 ms`, **2.28× faster** vs `v1.2.0`, **5.17× faster** vs `v1.0.0` — all 10 warps per real frame now total **`0.18 ms`**!).
- **Test 19 (`Nonlinear Stick Curve`, 24 frames):**
  - Learned `gamma = 2.0000` (true `2.00`), `dz = 0.1000` (true `0.10`), `gain = -3.0000` (true `-3.00`).
  - Velocity error at `[0.35, 0.65, 0.95]` = **`[0.00%, 0.00%, 0.00%]`** (vs **`239.80%`** linear error at `0.35` deflection!).
  - Curve warp consistency error: `1.88e-09 / 1.11e-09 rad`.
