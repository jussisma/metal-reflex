# ADR-003: Online Camera-Gain Auto-Calibration, GPU MV Estimator, Continuous Late-Latch Warp, and Ultra-Low-Latency Mode

- **Status:** Accepted
- **Date:** 2026-12-15
- **Scope:** Reflex 2 camera-motion estimation (`reflex_estimate_camera_mv`, `metal_reflex_measure_camera_from_mv`, `metal_reflex_observe_mv_async`, `metal_reflex_poll_observed_camera`), camera-gain calibration and continuous warp (`metal_reflex_feed_camera_observation`, `metal_reflex_record_live_input`, `metal_reflex_compute_continuous_warp`), Reflex 1 `METAL_REFLEX_MODE_ULTRA_LOW_LATENCY`
- **Related:** [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md), [`docs/INTEGRATION.md`](../INTEGRATION.md), [`docs/CHRONICLE.md`](../CHRONICLE.md), [`ADR-002`](ADR-002-foreground-safe-3d-frame-warp.md)

## Context

The v0.4 field telemetry probe (`USB gamepad -> MTLDrawable.presentedTime`) showed that late-latch frame warping physically cut live input-to-photon latency nearly in half at a 30 -> 120 FPS x4 present cadence (**~65 ms -> ~35.6 ms**). It also exposed a production-critical failure:

1. **Hardcoded angular gain causes camera "earthquake".** Driving the warp with a fixed `rx * 0.018 rad` ignored the engine's real sensitivity, acceleration curve, and axis sign. Any mismatch between assumed and real camera response made the warp over- or under-rotate every present slot, producing visible micro-shaking.
2. **Warping only intermediate frames breaks continuity.** Applying a residual warp to MFG frames at `t = 0.25/0.50/0.75` while leaving the real frame (`t = 1.0`) un-warped creates a step discontinuity at every real-frame cadence boundary.
3. **Blocking CPU readback stalls live renderers.** Reading background motion vectors for calibration is useless if it synchronizes the render thread on the GPU.
4. **Fixed queue/margin leaves latency on the table.** `ON` still uses the configured queue depth and safety margin; competitive live motion benefits from a mode that forces a single in-flight frame and minimal headroom.

The calibration must be 100 % engine-agnostic (no knowledge of the game's input curve), pure C11 on the CPU side, and must remain completely still until it has measured real background motion coherent with live input.

## Decision

### 1. GPU camera-motion estimator from engine motion vectors

`reflex_estimate_camera_mv` is an MSL 3.2 compute kernel in `shaders/reflex_warp.metal` that runs as a single 576-thread threadgroup (fixed 32 x 18 strided grid) over the engine's motion-vector texture:

- Input texture 0: `RG32Float`/`RG16Float` motion vectors storing `previous_uv - current_uv`; raw values are multiplied by `mv_scale_x/y` to produce UV units. Negative scales can flip sign conventions without changing the engine texture.
- Input texture 1: optional `R32Float` depth. When supplied, a 256-bin threadgroup histogram finds the median nearness (`nearness = d` for reversed-Z, `1 - d` for forward-Z); samples nearer than `median + max(0.25 * |median|, 0.0015)` are rejected as foreground occlusion. Without depth, no depth rejection runs.
- Each sample also converts its local UV shift into an exact per-sample rotation `(yaw, pitch)` using the sample's own screen ray and the inverse projection of its old ray (requires `fov_y_rad` and `aspect`). This is essential for wide-FOV correctness: averaging raw UV shifts over the screen has a FOV-dependent distortion (`1 + ndc_x^2 tan^2(fov/2)` for yaw), whereas averaging per-sample rotation is exact for any rotation and any occluder mask.
- A parallel sigma-clipped trimmed mean rejects residual MV outliers (e.g. moving foreground when no depth is supplied) and writes `ReflexMvResult`: the trimmed mean background UV shift `(mean_du, mean_dv)` plus the trimmed mean exact rotation `(mean_yaw_rad, mean_pitch_rad)`, valid counts, and fraction. Threadgroup reduction uses tree reductions over the 576 samples with `threadgroup_barrier`; memory footprint is ~24 KB.

The CPU side converts `(mean_du, mean_dv)` with `atan(2 * du * tan_half_fov_x)` / `atan(-2 * dv * tan_half_fov_y)` as the fallback, and prefers the FOV-exact `(mean_yaw_rad, mean_pitch_rad)` when samples are valid.

Two readback paths are provided:

- **Synchronous helper:** `metal_reflex_measure_camera_from_mv()` encodes onto a caller-supplied command buffer, commits it, waits, and returns the measured rotation. Intended for tests, offline tools, or engines that already accept a GPU sync point.
- **Non-blocking live path:** `metal_reflex_observe_mv_async()` encodes into the caller's command buffer using an 8-slot shared-memory readback ring and returns immediately. A completion handler stores the measured rotation and increments a generation counter; `metal_reflex_poll_observed_camera()` returns the latest result once without blocking. A live render thread never waits on CPU readback.

### 2. Online robust camera-gain auto-calibration

`metal_reflex_feed_camera_observation(ctx, input_x, input_y, measured_yaw_rad, measured_pitch_rad, frame_dt_s)` learns signed angular gains in **rad/s per unit input** online:

- Per-axis deadzone: `|input| > 0.08`.
- Coherence rejection: measured angular velocity must be between `0.05 rad/s` and `20 rad/s` (ignores zero-motion menus and high-velocity camera cuts).
- Innovation gate: once an axis is seeded, a candidate further than `max(0.6 * |learned|, 0.75 rad/s)` from the current estimate is rejected as an outlier.
- First accepted sample seeds the axis; subsequent accepted samples update via damped EMA (`alpha = 0.25`).
- `camera_gain_confidence` starts at 0 and approaches 1 (`conf += 0.15 * (1 - conf)` on each frame that updates at least one axis). `learned_gain_yaw`, `learned_gain_pitch`, and `camera_gain_confidence` are exposed in `MetalReflexStats`.

This learns sign automatically (e.g. inverted X yields a negative yaw gain) and refuses to warp while confidence is low.

### 3. Timestamped live-input ring and continuous late-latch warp

`metal_reflex_record_live_input(ctx, input_x, input_y, now_s)` records high-frequency (250–1000 Hz) timestamped input samples into a 512-entry ring buffer. `metal_reflex_compute_continuous_warp(ctx, frame_render_time_s, present_time_s, width, height, fov_y_rad, aspect, out_params)`:

1. Integrates `gain * input(t)` over `[frame_render_time_s, present_time_s]` piecewise across the input ring (holding the latest sample after the last recorded timestamp).
2. Applies `camera_gain_confidence`.
3. Smoothly saturates each axis with `conf * max_warp * tanh(raw / max_warp)` where `max_warp = 3.5 degrees`, preserving strict monotonicity and continuity while bounding warp excursions.
4. Fills a `MetalReflexWarpParams` ready for `metal_reflex_encode_frame_warp_ex()`.

Because the integral is a deterministic function of `present_time_s`, the same function drives intermediate frames (`t = 0.25/0.50/0.75`) and real frames (`t = 1.0`). As the present timestamp advances, the warp angle advances monotonically with zero step jumps; before calibration/input, it is exactly zero (no earthquake).

### 4. Ultra-low-latency mode

`METAL_REFLEX_MODE_ULTRA_LOW_LATENCY = 3` (selectable via `metal_reflex_set_mode`) adds a Reflex 1 mode that:

- forces `max_frames_in_flight = 1` regardless of the configured queue depth;
- uses a tight `0.35 ms` safety margin, shrinking to `0.18 ms` during rapid input/frame bursts (`0.35 * (1 - 0.25 * boost)`, floor `0.18 ms`);
- keeps the aggressive `max(EMA, p90)` CPU/GPU estimate pacing in the same unified sleep.

## Evidence (Apple M4 Max, headless)

From the v0.5 `make test` run (`docs/CHRONICLE.md` has the full captured output):

- **GPU MV estimator @ 1080p:** median **0.018–0.033 ms** across runs (well below the 0.05 ms target and 0.10 ms test limit; 0.0325 ms in the final capture) with a stationary foreground occluder over a rotating background; recovered yaw **2.500 deg** (true 2.500, **0.00 % error**) and pitch **-1.500 deg** (true -1.500, **0.00 % error**); async observe+poll path also recovered both axes with 0.00 % error.
- **Online auto-calibration (20 frames):** learned yaw **-2.4010** (true **-2.40**, **0.04 % error**, sign negative / inverted X), pitch **1.6002** (true **1.60**, **0.01 % error**), confidence **0.946** despite camera-cut and menu outlier frames.
- **Continuous warp monotonicity:** total camera angle at `t = 0.25/0.50/0.75/1.0` = **1.3508 / 2.5745 / 3.5938 / 4.3923 deg**, **0 backward steps**, **max jitter 0.00000 deg** (requirement `< 0.05 deg`). Uncalibrated warp is exactly zero.
- **Mode trial (40 frames, 80 passes):** `ULTRA_LOW_LATENCY` p50 **2.224 ms**, p95 **2.241 ms**, p99 **2.434 ms** vs `ON` p50 **3.439 ms** (1.215 ms tighter).

## Consequences

### Positive

- No hardcoded game sensitivity: gain and axis sign are learned from real background motion vectors and live input.
- Wide-FOV rotation estimation is exact because per-sample angular inversion is averaged instead of raw screen shifts.
- Live renderers never stall: GPU estimation is encoded into the frame command buffer and polled completed results.
- High-frequency input integration makes the warp strictly continuous across all present slots (intermediate and real frames), eliminating step discontinuities that caused camera earthquake.
- Confidence gating keeps the image completely still until calibration is coherent; outliers (cuts/menus) are rejected.
- `ULTRA_LOW_LATENCY` removes remaining queue and safety-margin latency while remaining selectable at runtime.

### Negative / trade-offs

- Engines must supply a motion-vector texture and either expose `fov_y_rad`/`aspect` or call the estimator with the frame's camera metadata. Engines with engine-specific motion-vector sign/scale conventions must set `mv_scale_x/y` (including negative signs).
- The estimator assumes a mostly background/midground static scene; if more than half the 32 x 18 grid is covered by near foreground, depth-median rejection cannot distinguish background and will fall back to sigma trimming on UV shifts.
- Gain calibration is per-axis linear for small input ranges; strong nonlinear acceleration curves are approximated by the damped EMA near the current input regime. Camera-cut detection is velocity/innovation based, so a slow scripted cut could temporarily bias gain until the next coherent observation.
- The smooth tanh clamp compresses warp amplitude near `±3.5 degrees`; large frame gaps asymptote rather than exceeding the safe clamp.
- Async observation uses a fixed 8-slot readback ring; a renderer that leaves more than 8 observation command buffers uncommitted/uncompleted at once will receive `false` from `metal_reflex_observe_mv_async()` (it never blocks).

## Alternatives considered

- **Hardcoded or engine-configured gain:** rejected — source of v0.4 earthquake; calibration must adapt at runtime to arbitrary engines/sensitivity curves.
- **CPU median of raw motion vectors with blocking getBytes readback:** rejected — stalls live renderers; GPU threadgroup histogram + shared-buffer completion ring keeps the render thread non-blocking.
- **Simple `atan(2*du*tan_x)` conversion of raw screen-mean MV:** rejected as the only path — correct only for narrow FOV/center samples; wide-FOV average shift is biased by `O(ndc_x^2 tan^2(fov/2))` (over 40 % at 65° vertical FOV). Kernel also computes per-sample exact rotation; simple formula remains fallback.
- **Per-frame discrete camera-angle step (only intermediate frames or only real frames):** rejected — creates cadence-boundary discontinuities; timestamped integration over `[render, present]` is additive and continuous.
- **Hard clamp to `±3.5 degrees`:** rejected in favour of smooth `tanh` saturation to preserve monotonicity and avoid derivative kinks during fast input bursts.
- **Always-on ultra mode:** rejected — keeps `OFF`/`ON`/`ON_PLUS_BOOST`/`ULTRA_LOW_LATENCY` explicit so callers can trade throughput/safety margin per title.
