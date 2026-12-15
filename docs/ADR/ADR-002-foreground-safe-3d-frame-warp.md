# ADR-002: Foreground-Safe 3D Frame Warp and Post-Warp Crisp HUD

- **Status:** Accepted
- **Date:** 2026-12-15
- **Scope:** Reflex 2 (`shaders/reflex_warp.metal`, `metal_reflex_encode_frame_warp_ex`, `metal_reflex_compute_mfg_residual_warp`)
- **Related:** [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md), [`docs/CHRONICLE.md`](../CHRONICLE.md)

## Context

Even with Reflex 1 pacing, the camera can move or the player can turn between when a frame's CPU simulation sampled input and when the frame is finally presented. Reflex 2 closes that gap by warping the rendered frame at the last moment before present, using the newest camera delta (yaw, pitch, and optional translation).

Several failure modes make a naive implementation unsuitable for real titles:

1. **Pure rotational warp ignores translation.** Rotating the source rays handles yaw/pitch exactly, but first-person strafing/forward movement causes parallax; without depth the reprojection cannot resolve it.
2. **Foreground smear during fast turns and disocclusions.** Bilinear sampling of a warped coordinate near a foreground silhouette mixes foreground colour with background behind it. When the camera turns, background pixels that were occluded in the old frame are exposed (disocclusion); sampling across the silhouette smears red/foreground colour into the background.
3. **HUD warping.** Reticles, minimaps, health bars and debug overlays live in screen space and must not move with the world. Warping them with the scene causes a visible swimming HUD and misaligned aiming reticles.
4. **Over-warping MFG frames.** Multi-Frame Generation interpolates camera motion by factor `t` (0 = last real frame, 1 = latest present time). Applying the full camera delta to an already-interpolated frame double-counts motion.

## Decision

### 1. Depth-aware backward reprojection with bounded fixed-point solve

The shader uses the convention:

```text
p_old = R_y(delta_yaw) * R_x(delta_pitch) * p_new + delta_pos
```

`depth_in` is an `R32Float` NDC depth texture of the source frame. It supports both forward-Z and reversed-Z through `depth_reversed_z`; decoding converts NDC depth to positive view-space `Z`:

```text
reversed:  denom = near + d * (far - near)
forward:   denom = far  - d * (far - near)
z = (far * near) / max(denom, 1e-6)
```

For each output pixel the shader builds the new-camera ray, rotates it by `R_y(delta_yaw) * R_x(delta_pitch)`, and computes the rotational projection as a baseline. With depth enabled, it estimates a ray scale `s` from the source depth and runs **two** fixed-point refinements:

```text
p = T + s * d
s = (decodeDepth(project(p)) - T.z) / d.z
```

Two iterations are sufficient for late-latch camera deltas (small rotations/translations) and keep the per-pixel cost below 0.1 ms at 1080p on M4 Max. If `depth_in` is `NULL` or near/far are invalid, the shader falls back cleanly to the pure rotational lookup (translation ignored).

### 2. Foreground protection via depth-gradient detection and hypothesis resolution

At the resolved source sample:

- Decode a 3×3 depth neighbourhood around the source pixel.
- Compute relative depth span `(zmax - zmin) / z_ref`.
- Treat `span > 0.035` as a silhouette/discontinuity.
- Also mark discontinuity when the fixed-point result's depth (`depth_expected = p.z`) differs from the sampled source depth by more than 2 % of `z_ref` — this catches cases where the solve landed on an occluded or newly disoccluded surface.

When a discontinuity is detected:

1. **Nearest-consistent depth hypothesis.** Each of the 3×3 depth samples is treated as a candidate surface: project it under translation, verify the projected old-frame depth agrees with the candidate within 2 %, and choose the nearest consistent `Z` (`zc < best_z`). This keeps foreground edges attached to the foreground object and lets newly revealed background resolve to the background surface behind the silhouette instead of clamping to the foreground.
2. **Bilateral 3×3 colour gather.** Colour taps are weighted by spatial proximity (center 1.0, axis 0.6, diagonal 0.35) and depth similarity `saturate(1 - |zq - z_ref| / (0.06 * z_ref))`. Taps across a depth discontinuity get zero weight, so foreground colour cannot bleed into background pixels.

For ordinary interior pixels the shader uses the bilinear sample directly, preserving image sharpness and quality.

### 3. Bilateral directional border/disocclusion fill

Pixels whose `old_uv` falls outside `[0,1]` are newly exposed by the camera turn. Instead of clamping (which stretches edge texels into long streaks), the shader estimates the exposure direction and gathers a center tap plus five taps (inward 1/2/3 pixels and lateral ±1 pixel) with spatial weights `{0.20, 0.14, 0.08, 0.15, 0.15}` and the same depth-similarity attenuation. Adjacent foreground pixels are rejected by depth difference, keeping the fill consistent with the background border.

### 4. Bit-exact HUD compositing after the warp

The optional `ui_tex` is read 1:1 at output pixel coordinates **after** the world warp:

```metal
const float4 ui = ui_tex.read(gid);
if (ui.a >= 0.999999f) {
    color_out.write(float4(ui.rgb, 1.0f), gid);
    return;
}
if (ui.a > 0.0f) {
    rgb = ui.rgb * ui.a + rgb * (1.0f - ui.a);
}
```

- Fully opaque UI pixels bypass the warped colour path entirely, so their RGB values are bit-exact at their original screen coordinates.
- Semi-transparent UI is alpha-blended after warping.
- Transparent UI (`alpha = 0`) leaves the warped world untouched.
- Output alpha is forced to 1.0.

### 5. Residual warp for MFG frames

`metal_reflex_compute_mfg_residual_warp()` computes the remaining camera delta for an MFG frame at interpolation `t`:

```text
residual = (1 - t) * delta_since_last_real_frame
```

Yaw, pitch, and translation are scaled; optional angular velocity (`angular_vel_* * time_since_last_real_frame_s`) overrides the yaw/pitch delta when available. The output is a validated `MetalReflexWarpParams` that can be passed directly to `metal_reflex_encode_frame_warp_ex()` with the generated frame's colour and depth and the HUD texture. This avoids double-warping: a frame generated at `t = 0.5` already contains half the delta and only receives the remaining half.

## Evidence (M4 Max, 1080p)

From the GPU verification suite (`make test`):

- **Rotational warp:** 22.97 dB unwarped → **57.21 dB** warped (+34.24 dB), GPU ~0.02–0.03 ms.
- **Depth-aware 3D + UI:** 11.44 dB unwarped → **56.72 dB** warped (+45.28 dB), ~0.09–0.12 ms; **110,304 opaque HUD pixels, 0 mismatches**.
- **Foreground-protected fast turn/parallax scene:** 1,899,322 background pixels, only 27 single-texel silhouette tolerance leaks, foreground interior PSNR **99.00 dB**, disoccluded-background silhouette PSNR **33.42 dB**, ~0.08–0.14 ms.
- **MFG residual warp:** at `t = 0.50`, 23.32 dB unwarped → **56.47 dB** warped (+33.15 dB).
- **Combined MFG + Reflex 2 x4 cadence (v0.4):** every intermediate `t = 0.25/0.50/0.75` maintains ~55 dB PSNR and **0 HUD mismatches** at **<0.2 ms GPU per warp**.

Exact dated numbers are recorded in [`docs/CHRONICLE.md`](../CHRONICLE.md).

## Consequences

### Positive

- Translation-aware reprojection works with standard `R32Float` depth, forward or reversed-Z.
- Foreground silhouettes stay clean during fast turns; no long foreground smears across disoccluded background.
- HUD elements stay pixel-perfect and screen-anchored without a separate UI pass.
- The same kernel works for real frames and MFG frames via residual parameters; MFG correction is exact in the linear camera model and costs one compute dispatch per generated frame.
- Pure rotational fallback keeps the API usable when no depth buffer is available.

### Negative / trade-offs

- Depth-aware mode requires an `R32Float` depth texture matching the colour resolution and correct near/far/reversed-Z metadata; wrong metadata produces wrong parallax.
- The silhouette hypothesis search and bilateral gather cost extra depth reads on discontinuity pixels only; interior pixels remain a single bilinear sample. Measured worst-case remains well below 0.25 ms at 1080p.
- The shader assumes a single camera delta and a depth-based static world; dynamic moving objects cannot be reprojected from static depth alone.
- Fixed 2-iteration solve is tuned for small late-latch deltas; extremely large camera jumps (screen-space teleports) should be handled by re-rendering rather than warping.
- HUD compositing requires an extra texture read per pixel; output alpha is forced opaque.

## Alternatives considered

- **Rotational-only warp:** rejected as default — cheap and exact for pure turns, but fails on strafing/walking parallax. Retained as fallback when `depth_in == NULL`.
- **Nearest-neighbor warp:** rejected — cheapest but aliases badly on camera motion; bilinear + depth-aware gather preserves quality.
- **Full deferred render / re-render scene at present:** highest quality but far more expensive; late-latch warp is designed as a sub-0.25 ms correction.
- **Warping the composited frame including UI:** rejected — moves HUD with world; post-warp 1:1 UI read is simpler and guarantees bit-exact HUD.
- **Plain clamp border extension:** rejected — produces visible streaks during fast turns; bilateral directional fill is depth-aware and bounded to 6 taps.
