# ADR-001: p90 + EMA Low-Latency Pacing with `MTLSharedEvent`

- **Status:** Accepted
- **Date:** 2026-12-15
- **Scope:** Reflex 1 (`metal_reflex_sleep`, `metal_reflex_mark_sim_*`, `metal_reflex_attach_command_buffer`, `metal_reflex_set_mode`)
- **Related:** [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md), [`docs/CHRONICLE.md`](../CHRONICLE.md)

## Context

Metal renderers commonly keep 2–3 frames in flight so the CPU can record frame *N+1* while the GPU executes frame *N*. That improves throughput but raises input-to-photon latency by whole frame periods:

- At 30 FPS one frame period is 33.33 ms.
- A 3-in-flight queue means the CPU can be 2–3 frames ahead of the GPU; a new input sample cannot influence photons until all queued frames drain.
- At 30 FPS that backlog adds roughly **60–70 ms** on top of one frame's execution time. The v0.3 `make bench` run measured a 3-queue (`OFF`) p50 of **100.346 ms** at a 33.33 ms budget, versus **34.206 ms** with a 1-in-flight cap (`ON`) — a 66 ms reduction. The v0.4 run showed the same pattern (3-queue p50 121.973 ms vs ON 42.735 ms under the calibrated 30 FPS workload).

Two timing problems remain even after capping queue depth:

1. **When to start the next frame.** Starting immediately keeps the GPU saturated but starts CPU simulation too early, making input stale. Sleeping unconditionally wastes frame time and adds stutter if the guess is wrong.
2. **How to estimate frame cost.** A raw EMA responds slowly to sudden GPU/CPU cost steps and can under-sleep after a spike, causing the CPU to wake late and the GPU to go idle ("micro-stutter"). Using only the instantaneous last sample reacts to one-off outliers and over-sleeps aggressively.

Additionally, an application may want a frame-rate cap (`target_fps`, e.g. 60/120/144 Hz) without layering a second independent pacing loop on top of the latency sleep.

## Decision

1. **Cap in-flight frames with an `MTLSharedEvent`.** Each attached command buffer signals an increasing event value. Before starting a frame, `metal_reflex_sleep()` waits until all but `max_frames_in_flight` submitted frames are complete. The default and recommended value is 1. The wait is a hard cap enforced independently of any sleep heuristic.

2. **Use a late-latch adaptive sleep before input sampling.** The GPU completion time is predicted from `MTLCommandBuffer.GPUEndTime - GPUStartTime` in the completion handler, and from the pending queue backlog in `attach_command_buffer()`. The sleep target is:

   ```text
   sleep_target_ms = (predicted_gpu_end - now) - max(ema_cpu, p90_cpu) - margin
   ```

   clamped to a sane positive window ([0.05 ms, 50 ms] effective range). The goal is to have the CPU wake just early enough that input sampling and command encoding finish as the GPU becomes free.

3. **Blend EMA with a 32-frame rolling p90.** The library keeps both an EMA (α = `config.ema_alpha`, default 0.25) and a sorted 32-sample rolling window. It uses the **maximum** of the two for both CPU and GPU estimates:

   ```text
   gpu_ms = max(ema_gpu_ms, p90_gpu_ms)
   cpu_ms = max(ema_cpu_sim_ms, p90_cpu_sim_ms)
   ```

   p90 is computed with rank `ceil(0.9 * sample_count)` over the 32 most recent completed samples.

4. **Unify `target_fps` pacing in the same sleep.** When `config.target_fps > 0`, the frame period deadline `last_frame_start + 1000/target_fps` is evaluated in the same `metal_reflex_sleep()` call and the larger of the two sleeps is taken. This avoids two competing timers and lets the GPU-overlap sleep and cadence cap cooperate.

5. **Expose three explicit modes.**

   | Mode | Behaviour |
   |---|---|
   | `METAL_REFLEX_MODE_OFF` | Complete bypass: `metal_reflex_sleep()` returns immediately with `last_sleep_ms = 0`. No shared-event wait, no adaptive sleep, no `target_fps` sleep, no frame acceleration. The caller owns queue depth (e.g. a 3-frame ring). |
   | `METAL_REFLEX_MODE_ON` (default) | Hard in-flight cap (`max_frames_in_flight`), adaptive EMA+p90 sleep with the configured `safety_margin_ms`, and `target_fps` cap. |
   | `METAL_REFLEX_MODE_ON_PLUS_BOOST` | Same as `ON`, but the effective safety margin is tightened to `margin * (0.45 - 0.35 * boost)` (floor 0.02 ms), where `boost` is a 0–1 burst detector updated on frame intervals and simulation starts. Starts at 45 % of the configured margin and approaches 10 % during rapid input/frame bursts; relaxes when cadence settles. |

   `boost_level` rises by 0.35 when a frame or sim-start interval is `< 8 ms` or `< 65 %` of the smoothed frame interval, and decays (`×0.82` on frame start, `×0.85` on sim start) otherwise.

## Why p90 + EMA beats raw EMA

- **EMA alone responds too slowly to step increases.** If the GPU cost jumps from 8 ms to 12 ms, the EMA only moves partway toward 12 ms on the first frame. The sleep calculation then subtracts too little GPU time (or predicts too early) and wakes up late, starving the GPU. The p90 sample is already at the new cost as soon as enough of the 32-frame window reflects it, and at minimum the EMA eventually catches up; taking the maximum gives the conservative value immediately after a one-frame spike.
- **Instantaneous timing alone is noisy.** One OS preemption or shader-cache miss would cause the pacer to sleep excessively for many frames, lowering frame rate. The p90 window ignores the top 10 % of outliers while still representing sustained tail cost over the last 32 frames; the EMA smooths the central tendency. Together, transient spikes do not force permanent over-sleep, and sustained increases are not under-estimated.
- **The maximum is intentionally asymmetric.** Under-sleeping produces visible GPU idle gaps and micro-stutter; over-sleeping by a fraction of the safety margin is much cheaper. Using `max(EMA, p90)` biases the estimator toward avoiding under-sleep while the `safety_margin_ms` keeps a controllable headroom.
- **p90 catches tail latency rather than mean.** In a 32-frame window, p90 corresponds to the third-worst sample (`ceil(28.8) = 29`). That captures frame-time spikes that affect 5–10 % of frames without letting a single outlier dominate.

## Why 1-in-flight reduces latency

With `max_frames_in_flight = 1`, the GPU can still run frame *N* while the CPU waits; only the start of frame *N+1* is delayed until frame *N* signals. Latency from input sampling to GPU completion becomes approximately one CPU simulation slice plus one GPU frame, instead of queued GPU work multiplied by queue depth. The controlled benchmark demonstrates the effect at both target cadences (see `CHRONICLE.md` for full tables). `ON_PLUS_BOOST` trades a small amount of safety headroom for lower latency during rapid input bursts; in the v0.3 mode test it reduced p50 from 3.173 ms (`ON`) to 2.292 ms (`ON_PLUS_BOOST`).

## Consequences

### Positive

- Input-to-photon latency is dominated by one frame instead of queue depth; measured 30 FPS p50 drops by roughly 66 ms in the controlled benchmark.
- `OFF`/`ON`/`ON_PLUS_BOOST` gives an explicit A/B/C switch for debugging and per-title tuning without recompiling.
- `target_fps` caps work within the existing sleep; there is no second timer race.
- The `MTLSharedEvent` wait guarantees the cap even if sleeping logic is bypassed or mispredicted.

### Negative / trade-offs

- `ON` deliberately leaves the GPU idle between the end of frame *N* and the start of frame *N+1*; peak throughput is lower than a deep queue. This is the intended latency/throughput trade.
- `ON_PLUS_BOOST` can occasionally under-sleep if the burst detector is wrong; the safety margin floor (0.02 ms) and hard event wait bound the failure.
- Predictions use the EMA/p90 of completed frames, so the first few frames after context creation are less accurate until the windows fill.
- `OFF` bypasses `target_fps` as well; callers using `OFF` must implement their own frame cap.

## Alternatives considered

- **Raw EMA only:** rejected — lags spikes and allows under-sleep after cost increases.
- **Instantaneous last-frame timing:** rejected — too sensitive to one-off OS/GPU outliers.
- **Fixed sleep baked into the game loop:** rejected — breaks when render cost changes or the title changes FOV/resolution/refresh rate.
- **CPU spin without `MTLSharedEvent`:** rejected — cannot know GPU completion across processes/queues safely; event signaling is the portable Metal primitive.
- **Separate `target_fps` timer thread:** rejected — adds scheduler jitter and split wakeups; a single unified sleep deadline is simpler and more accurate.
