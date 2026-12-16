# ADR-011: Action-Warp (Steering Lean & Trigger Kick), Reactive 144–300 Hz Reticle Overlay & Input-Read Late-Latching Alignment

- **Status:** Accepted
- **Date:** 2026-12-16
- **Version:** `metal-reflex v1.4.0`
- **Supersedes:** none (extends ADR-007 through ADR-010)

---

## Context

`metal-reflex v1.3.0` reduced Reflex 2 `x10` late-latch camera warp to `0.018 ms` median and achieved `0.00 %` fine-aim velocity error on nonlinear gamepad stick curves. However, on low-rate simulations (e.g., 30 Hz = `33.3 ms` per real frame), non-camera player actions — sudden steering/strafe deflections on the left stick and trigger pulls while aiming — still waited up to a full `33 ms` real frame before showing any visual confirmation on screen. In addition, Reflex 1 pacing aligned its sleep solely to `mark_sim_start()` without knowing how far into the CPU frame the engine actually sampled input.

---

## Decision

1. **Zero-drift Action-Warp (`MetalReflexActionConfig`, `metal_reflex_set_action_config`, `metal_reflex_record_action`, `metal_reflex_apply_action_warp`):**
   - **Steering / Strafe Anticipation (`enable_steering_lean`):** computes a high-pass transient `delta_ls = left_stick_x - ls_x_ema` (`tau = 25 ms`), mapping sudden lateral deflections through `tanh` into bounded micro-yaw (`±0.35°` default) and screen roll (`±0.25°` default) that decay smoothly to `0.000°` during steady holds or rest (zero permanent camera tilt).
   - **Aim & Trigger Kick (`enable_trigger_kick`):** on a rising edge of `right_trigger` (above `0.22` with `75 ms` cooldown), injects a crisp decaying micro-pitch kick (`+0.18°` default) + FOV zoom pulse (`+0.4 %` default) when aiming (`left_trigger >= 0.45`), or a gentler 45 % FOV pulse on hip-fire/acceleration, decaying exponentially (`tau = 28 ms`) back to exact zero.
   - **Automatic composition & roll-safe overscan:** `compute_lead_warp()` and `compute_extrap_residual_warp()` compose active action-warp deltas automatically (zero effect when disabled). Auto-overscan accounts for `|delta_roll_rad|` so rolled corners never clamp or smear screen borders.

2. **6-bit `MTLFunctionConstantValues` PSO Specialization (`FC_HAS_RETICLE`) & Reactive 144–300 Hz Reticle Overlay:**
   - Expanded `pso_warp_variants` from 32 to 64 slots (`FC_HAS_RETICLE [[function_constant(5)]]`) and `ReflexWarpUniforms` to 160 bytes (`cos_roll`, `sin_roll`, `reticle_pulse`, `reticle_radius_px`, `has_roll`).
   - When `FC_HAS_RETICLE == false`, zero reticle instructions exist in the compiled pipeline (`x10` warp stays **`0.019 ms`**).
   - When `FC_HAS_RETICLE == true`, an anti-aliased center dot + 4 short dark-outlined ticks render in the same warp pass (early `±20 px` bounding-box skip keeps 99.92 % of pixels untouched) and contract/highlight instantaneously on `reticle_pulse > 0` (`x10` with reticle: **`0.020–0.038 ms`**).

3. **Reflex 1 Input-Read Alignment (`metal_reflex_mark_input_read`):**
   - Tracks `ema_input_read_offset_ms` between `mark_sim_start()` and `mark_input_read()` (exported in `MetalReflexStats`), advancing the Reflex 1 wake target by `min(0.5 * offset, 1.5 ms)` only when enabled by callers.

---

## Verified Measurements (Apple M4 Max, 1080p, universal `x86_64 arm64`)

Strict `make clean && make all && ./build/test_reflex_gpu && make bench` (**21/21 PASS**):

- **Test 20 (`Action-Warp: Steering Lean + Trigger Kick + MV+Depth Lock`):**
  - Steering step: `0.3453° yaw / 0.2467° roll` → after `160 ms`: `0.0020° / 0.0014°` (zero permanent tilt).
  - Trigger kick: `+0.1800° pitch`, `+0.400 %` FOV → after `160 ms`: `0.0006°`.
  - Under active roll + pitch + FOV punch on 3rd-person scene: **`0/134,848`** character interior mismatches, **`0`** background leaks.
- **Test 21 (`Reactive 144–300 Hz Reticle Overlay + Input-Read Alignment`):**
  - Reticle OFF: bit-exact (`off_bit_exact = 1`).
  - Reticle ON: `128` active center pixels, `136` pulse contraction/highlight pixel diffs, **`0`** diffs outside `±20 px` box; `x10` GPU median **`0.0203–0.0376 ms`**; `input_read_offset = 0.250 ms`.
- **`make bench`:** `depth+3D warp pass = 0.0630 ms`, `x10` coupled warp median **`0.019 ms`** (`max 0.022 ms`).

---

## Consequences

- **Positive:** 100 % ABI backwards-compatible (`1.4.0`, trailing struct fields only); gives `< 3 ms` visual feedback for steering onsets and trigger pulls at zero extra GPU pass cost; keeps `x10` camera warp under `0.02 ms`.
- **Trade-off:** Action-Warp and Reticle Overlay default to OFF in `MetalReflexContext` so integrators explicitly opt in and tune amplitudes per camera/genre.
