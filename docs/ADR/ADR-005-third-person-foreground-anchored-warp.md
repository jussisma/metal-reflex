# ADR-005: Third-Person Foreground-Anchored Depth-Gated Frame Warp (`v0.7.0`)

- **Status:** Accepted (implemented in v0.7.0)
- **Date:** 2026-12-15

## Context

Live A/B testing in v0.6.2 (`0` = warp OFF, `+1` = warp ON, `-1` = sign flip) proved that full-screen rotational frame warp works cleanly for first-person viewports where HUD/viewmodels are composited post-warp, but visually shakes a centered third-person avatar (`±35 px`) because the character orbits at a fixed screen anchor while only the world background rotates.

## Decision

1. **Append `float foreground_lock_depth_m`** to `MetalReflexWarpParams` (zero-init preserves legacy/FPS behavior) and pack it into `ReflexWarpUniforms.fg_lock_depth_m` (preserving the exact 64-byte uniform layout).
2. **Depth-gated foreground anchoring in `shaders/reflex_warp.metal`:**
   - When `has_depth != 0` and `fg_lock_depth_m > 0.0`:
     - Pixels with view-space depth `z_here <= fg_lock_depth_m` remain **100% locked to their exact screen coordinate `uv`** (with crisp post-warp `ui_tex` compositing preserved).
     - Background pixels (`z_here > fg_lock_depth_m`) reproject normally with overscan + mirrored-blur border guard.
     - If a warped background ray lands inside the locked foreground character's depth footprint (`z_ref <= fg_lock_depth_m`), the kernel never copies foreground pixels into the background; it steps outward along the warp displacement to recover the adjacent unoccluded background surface.

## Verification (Apple M4 Max, 1080p, universal `x86_64 arm64`, Test 13)
- Synthetic third-person scene (`240×440` foreground character at `z = 2.0 m`, rotating background at `z = 20.0 m`, `yaw = +2.5°`, `pitch = -0.5°`, `foreground_lock_depth_m = 4.0 m`):
  - **`fg_mismatches = 0`** (0/105,600 character pixels displaced — **zero character shake**).
  - **`bg_char_leaks = 0`** (zero foreground pixels smeared into the background).
  - **`bg_PSNR = 46.97 dB`** (vs ~22 dB unwarped).
