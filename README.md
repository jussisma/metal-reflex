# metal-reflex — Low-Latency Pacing (Reflex 1) & Late-Latch Camera Frame Warp (Reflex 2) for Apple Metal

Engine-agnostic, zero-dependency low-latency library for Apple Silicon Macs written in C11 / Objective-C / MSL 3.2.

## Two Decoupled Modules
1. **Reflex 1 (`metal_reflex_sleep` + `MTLSharedEvent` pacing):** caps in-flight GPU queue depth to 1 and adaptively sleeps right before input sampling (`XInput` / `GameController` / mouse) so the game reads input at the latest possible millisecond before GPU execution.
2. **Reflex 2 (`metal_reflex_encode_frame_warp`, MSL 3.2):** late-latch rotational camera reprojection warp + border disocclusion fill executed right before `present` (compatible with both real frames and `metal-mfg` generated frames).

## Build & GPU Verification (Apple Silicon)
```sh
make test
```
