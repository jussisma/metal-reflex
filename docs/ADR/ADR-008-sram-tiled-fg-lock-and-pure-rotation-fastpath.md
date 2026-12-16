# ADR-008: Cooperative `18×18` SRAM FG-Lock Tile & Pure-Rotation Fast Path (v1.1.0)

- **Status:** Accepted & Implemented (`v1.1.0`)
- **Date:** 2026-12-16
- **Related:** `ADR-005`, `ADR-006`, `ADR-007`

## Context

In `v1.0.0`, `reflex_frame_warp` achieved `+37.33 dB` on sloped-road MV+Depth
character locking (`20.93 → 58.26 dB`, `0/134,848` character mismatches, `0` leaks),
but executed `21–48` global depth reads, `9` global MV reads, and `21–48` floating-point
depth-decode divisions per pixel on 1080p frames:
- Even on pure rotational warps (`delta_pos == 0`, 100% of live Reflex 2 camera warps),
  the shader ran a 2-iteration translational fixed-point solver and a 3×3 depth-gradient +
  parallax hypothesis search that are mathematically depth-independent no-ops when
  `delta_pos == 0`.
- The 3×3 foreground-lock coverage loop evaluated `reflex_is_fg_locked()` 9 times per
  pixel (18.6 M global depth/MV fetches per 1080p frame), pushing Test 17 (`MV+Depth`)
  to `0.232–0.431 ms` per warp (`2.3–4.3 ms/real-frame` at `x10` / 300 FPS).

## Decision

1. **Host-precomputed uniforms (`ReflexWarpUniforms` = 128 bytes, 16-byte aligned):**
   - Precompute `cos_yaw`, `sin_yaw`, `cos_pitch`, `sin_pitch`, `inv_tan_x`, `inv_tan_y`,
     exact raw-NDC cutoff `fg_lock_ndc`, `fg_static_mv_max_px_sq`, and `has_translation`
     once per dispatch on the CPU (zero per-pixel trig, divisions, or `sqrt`).
2. **Zero-division / zero-sqrt `reflex_is_fg_locked_fast()`:**
   - Compare raw NDC depth directly against `fg_lock_ndc` (`reversed_z ? d >= cut : d <= cut`)
     and reject far pixels before touching `mv_in`; test squared MV magnitude against
     `fg_static_mv_max_px_sq`.
3. **Cooperative `18×18` threadgroup SRAM foreground-lock tile (`tg_fg[18][18]` = 324 B):**
   - Dispatch full `16×16` threadgroups (`dispatchThreadgroups`), cooperatively evaluating
     `reflex_is_fg_locked_fast()` ~1.27 times per thread (7× fewer global depth/MV reads)
     and deriving threadgroup-wide `tg_any_fg` and `tg_all_fg` fast paths:
     - Background-only threadgroups (~85–90% of screen): skip the 3×3 loop completely.
     - Deep character interior threadgroups: take the `uv_zoomed` anchor fast path directly.
     - Silhouette threadgroups (~1% of screen): count 3×3 coverage from threadgroup SRAM.
4. **Pure-rotation fast path (`has_translation == 0`):**
   - Skip the translation fixed-point solver, 3×3 depth gradient, and 3×3 parallax
     hypothesis search while preserving the single raw-NDC foreground-footprint guard
     (`old_uv` landing inside locked character recovers adjacent background cleanly).
   - On `has_translation != 0` (3D translational warps), keep full silhouette hypothesis
     resolution with raw-NDC flat-surface rejection and `half3` bilateral accumulation.

## Verified Results (`v1.1.0`, strict `make clean && make test && make bench`, Apple M4 Max, 1080p)

| Test / Benchmark (1920×1080) | `v1.0.0` | **`v1.1.0`** | Speedup | Quality / Correctness |
|---|---:|---:|---:|---|
| **Test 17 — MV+Depth Character-Only Lock** | 0.232–0.431 ms | **0.096 ms** (max `0.097`) | **2.4×–4.5×** | `58.26 dB` road, `0/134,848` char, `0` leaks |
| **Test 16 — Auto FG-Lock Zero-Shake Warp** | 0.207–0.391 ms | **0.099 ms** | **2.1×–3.9×** | `57.57 dB` bg, `0/182,299` char, `0` leaks |
| **Test 15 — Coupled `x10` Residual + FG-Lock** | 0.223–0.382 ms | **0.093 ms** | **2.4×–4.1×** | `0/106,320` char, `0` leaks, `3.333 ms` rev |
| **Test 14 — 3rd-Person FG Lock + 2px Feather** | 0.243–0.397 ms | **0.104 ms** | **2.3×–3.8×** | `46.99 dB` bg, `0` char mismatches, `0` leaks |
| **`make bench` — `x10` (30→300 FPS) GPU/warp** | 0.093 ms | **0.038 ms** (max `0.041`) | **2.45×** | **0.38–0.96 ms total per real frame at `x10`!** |

All **17/17** strict GPU tests pass with zero warnings (`-Wall -Wextra -Werror`) on
universal `arm64 + x86_64`.
