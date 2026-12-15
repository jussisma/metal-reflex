#ifndef METAL_REFLEX_H
#define METAL_REFLEX_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MetalReflexContext MetalReflexContext;

// Number of samples in the rolling percentile estimator (p90).
#define METAL_REFLEX_ROLLING_WINDOW 32
// Number of samples in the rolling input-to-photon latency percentile window.
#define METAL_REFLEX_LATENCY_WINDOW 128

// v0.3 Reflex 1 operating modes.
typedef enum MetalReflexMode {
    METAL_REFLEX_MODE_OFF = 0,            // No queue cap / no adaptive sleep (caller manages queue)
    METAL_REFLEX_MODE_ON = 1,             // Default: 1-in-flight cap + adaptive sleep + margin
    METAL_REFLEX_MODE_ON_PLUS_BOOST = 2   // ON + tighter dynamic safety margin during rapid input bursts
} MetalReflexMode;

typedef struct MetalReflexConfig {
    uint32_t max_frames_in_flight; // Recommended: 1 for lowest latency
    double safety_margin_ms;       // Headroom before GPU idle (e.g. 0.75 ms)
    double ema_alpha;              // Smoothing factor for CPU/GPU time estimates (e.g. 0.2)
    bool enable_frame_warp;        // Compile MSL 3.2 late-latch camera warp pipeline
    double target_fps;             // Optional frame-rate cap (0.0 = uncapped, e.g. 60.0 / 120.0)
} MetalReflexConfig;

typedef struct MetalReflexWarpParams {
    uint32_t width;
    uint32_t height;
    float delta_yaw_rad;   // Late-latch horizontal camera rotation since render start
    float delta_pitch_rad; // Late-latch vertical camera rotation since render start
    float fov_y_rad;       // Vertical field of view in radians
    float aspect;          // width / height

    // --- v0.2 extensions (zero-initialise for pure rotational warp) ---
    float delta_pos[3];    // Camera translation delta in old-camera space (+x right, +y down, +z forward)
    bool depth_reversed_z; // true when depth_in is reversed-Z (1 = near plane, 0 = far plane)
    float near_plane;      // Near plane distance (> 0)
    float far_plane;       // Far plane distance (> near_plane)
} MetalReflexWarpParams;

typedef struct MetalReflexStats {
    double ema_cpu_sim_ms;
    double ema_gpu_ms;
    double last_sleep_ms;
    double last_input_to_gpu_done_ms;
    uint64_t frames_paced;
    uint64_t frames_warped;

    // --- v0.2 extensions ---
    double p90_cpu_sim_ms;             // 90th percentile CPU sim time over last 32 frames
    double p90_gpu_ms;                 // 90th percentile GPU time over last 32 frames
    double last_input_to_submit_ms;    // Input/sim start -> command buffer submit
    double last_submit_to_gpu_done_ms; // Command buffer submit -> GPU completion

    // --- v0.3 extensions: rolling input-to-photon latency percentiles (128-frame window) ---
    double p50_latency_ms;
    double p95_latency_ms;
    double p99_latency_ms;
    double min_latency_ms;
} MetalReflexStats;

// v0.3: Inputs for metal_reflex_compute_mfg_residual_warp().
// An MFG-generated frame is interpolated by interpolation_t (0 = last real frame,
// 1 = latest present time). The residual camera motion from the generated frame
// to the latest present camera pose is (1 - t) * delta_since_last_real_frame.
typedef struct MetalReflexMfgWarpInput {
    uint32_t width;
    uint32_t height;
    float fov_y_rad;
    float aspect;
    float interpolation_t;          // Generated-frame interpolation factor in [0, 1]
    float delta_yaw_rad;            // Latest camera yaw delta since the last real frame
    float delta_pitch_rad;          // Latest camera pitch delta since the last real frame
    float delta_pos[3];             // Latest camera translation delta since the last real frame
    float angular_vel_yaw_rad_s;    // Optional: if time_since_last_real_frame_s > 0, overrides delta
    float angular_vel_pitch_rad_s;  // Optional: latest angular velocity (rad/s)
    float time_since_last_real_frame_s; // Seconds since last real frame (for angular velocity)
    float near_plane;               // Used when has_depth == true
    float far_plane;
    bool depth_reversed_z;
    bool has_depth;
} MetalReflexMfgWarpInput;

MetalReflexContext *metal_reflex_create(void *mtl_device, const MetalReflexConfig *config);
void metal_reflex_destroy(MetalReflexContext *ctx);

// Reflex 1: Call right BEFORE sampling input (gamepad/mouse) for the next frame.
// Waits on MTLSharedEvent so at most max_frames_in_flight are queued, then sleeps
// adaptively so input is sampled as late as possible before GPU work starts.
// When config.target_fps > 0, frame starts are also paced to at least that interval.
void metal_reflex_sleep(MetalReflexContext *ctx);

// Mark CPU simulation/input window for adaptive pacing.
void metal_reflex_mark_sim_start(MetalReflexContext *ctx);
void metal_reflex_mark_sim_end(MetalReflexContext *ctx);

// Attach GPU completion event + timing hook to a frame's MTLCommandBuffer before commit.
void metal_reflex_attach_command_buffer(MetalReflexContext *ctx, void *mtl_command_buffer);

// Reflex 2: Late-latch camera frame warp right before present (works on both real and MFG frames).
// Pure rotational warp; equivalent to metal_reflex_encode_frame_warp_ex with NULL depth/ui.
bool metal_reflex_encode_frame_warp(
    MetalReflexContext *ctx,
    void *mtl_command_buffer,
    void *color_in,  // id<MTLTexture>
    void *color_out, // id<MTLTexture>
    const MetalReflexWarpParams *params
);

// Reflex 2 v0.2: Depth-aware 3D rotational + translational reprojection with optional crisp
// 1:1 UI overlay composited AFTER the warp.
// - depth_in: optional id<MTLTexture> in MTLPixelFormatR32Float (dimensions >= width x height,
//   NDC depth in [0,1], laid out as configured by params->depth_reversed_z). NULL => fall back
//   to pure rotational warp (translation ignored).
// - ui_tex: optional id<MTLTexture> (e.g. RGBA8Unorm/BGRA8Unorm) sampled 1:1 at output pixel
//   coordinates. Opaque UI pixels are preserved bit-exactly; alpha 0 leaves the warped world.
//   NULL => no overlay.
bool metal_reflex_encode_frame_warp_ex(
    MetalReflexContext *ctx,
    void *mtl_command_buffer,
    void *color_in,  // id<MTLTexture>
    void *depth_in,  // optional id<MTLTexture> (R32Float), may be NULL
    void *ui_tex,    // optional id<MTLTexture>, may be NULL
    void *color_out, // id<MTLTexture>
    const MetalReflexWarpParams *params
);

// v0.3: Select Reflex 1 mode at runtime. New contexts default to METAL_REFLEX_MODE_ON.
void metal_reflex_set_mode(MetalReflexContext *ctx, MetalReflexMode mode);
MetalReflexMode metal_reflex_get_mode(const MetalReflexContext *ctx);

// v0.3: Compute the exact late-latch warp parameters for an MFG-generated frame
// right before present. Returns false on invalid input.
bool metal_reflex_compute_mfg_residual_warp(
    const MetalReflexMfgWarpInput *input,
    MetalReflexWarpParams *out_params
);

// v0.3: Clear rolling latency percentile samples (keeps adaptive CPU/GPU estimates).
void metal_reflex_reset_latency_stats(MetalReflexContext *ctx);

void metal_reflex_get_stats(const MetalReflexContext *ctx, MetalReflexStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif // METAL_REFLEX_H
