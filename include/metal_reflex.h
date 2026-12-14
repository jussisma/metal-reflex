#ifndef METAL_REFLEX_H
#define METAL_REFLEX_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MetalReflexContext MetalReflexContext;

typedef struct MetalReflexConfig {
    uint32_t max_frames_in_flight; // Recommended: 1 for lowest latency
    double safety_margin_ms;       // Headroom before GPU idle (e.g. 0.75 ms)
    double ema_alpha;              // Smoothing factor for CPU/GPU time estimates (e.g. 0.2)
    bool enable_frame_warp;        // Compile MSL 3.2 late-latch camera warp pipeline
} MetalReflexConfig;

typedef struct MetalReflexWarpParams {
    uint32_t width;
    uint32_t height;
    float delta_yaw_rad;   // Late-latch horizontal camera rotation since render start
    float delta_pitch_rad; // Late-latch vertical camera rotation since render start
    float fov_y_rad;       // Vertical field of view in radians
    float aspect;          // width / height
} MetalReflexWarpParams;

typedef struct MetalReflexStats {
    double ema_cpu_sim_ms;
    double ema_gpu_ms;
    double last_sleep_ms;
    double last_input_to_gpu_done_ms;
    uint64_t frames_paced;
    uint64_t frames_warped;
} MetalReflexStats;

MetalReflexContext *metal_reflex_create(void *mtl_device, const MetalReflexConfig *config);
void metal_reflex_destroy(MetalReflexContext *ctx);

// Reflex 1: Call right BEFORE sampling input (gamepad/mouse) for the next frame.
// Waits on MTLSharedEvent so at most max_frames_in_flight are queued, then sleeps
// adaptively so input is sampled as late as possible before GPU work starts.
void metal_reflex_sleep(MetalReflexContext *ctx);

// Mark CPU simulation/input window for adaptive pacing.
void metal_reflex_mark_sim_start(MetalReflexContext *ctx);
void metal_reflex_mark_sim_end(MetalReflexContext *ctx);

// Attach GPU completion event + timing hook to a frame's MTLCommandBuffer before commit.
void metal_reflex_attach_command_buffer(MetalReflexContext *ctx, void *mtl_command_buffer);

// Reflex 2: Late-latch camera frame warp right before present (works on both real and MFG frames).
bool metal_reflex_encode_frame_warp(
    MetalReflexContext *ctx,
    void *mtl_command_buffer,
    void *color_in,  // id<MTLTexture>
    void *color_out, // id<MTLTexture>
    const MetalReflexWarpParams *params
);

void metal_reflex_get_stats(const MetalReflexContext *ctx, MetalReflexStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif // METAL_REFLEX_H
