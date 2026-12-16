#ifndef METAL_REFLEX_H
#define METAL_REFLEX_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define METAL_REFLEX_VERSION_MAJOR 1
#define METAL_REFLEX_VERSION_MINOR 4
#define METAL_REFLEX_VERSION_PATCH 0
#define METAL_REFLEX_VERSION_STRING "1.4.0"

typedef struct MetalReflexContext MetalReflexContext;

// Number of samples in the rolling percentile estimator (p90).
#define METAL_REFLEX_ROLLING_WINDOW 32
// Number of samples in the rolling input-to-photon latency percentile window.
#define METAL_REFLEX_LATENCY_WINDOW 128

// Reflex 1 operating modes.
typedef enum MetalReflexMode {
    METAL_REFLEX_MODE_OFF = 0,            // No queue cap / no adaptive sleep (caller manages queue)
    METAL_REFLEX_MODE_ON = 1,             // Default: in-flight cap + adaptive sleep + margin
    METAL_REFLEX_MODE_ON_PLUS_BOOST = 2,  // ON + tighter dynamic safety margin during rapid input bursts
    METAL_REFLEX_MODE_ULTRA_LOW_LATENCY = 3 // v0.5: forces 1-in-flight, 0.35 ms safety margin, aggressive p90+EMA pacing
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

    // --- v0.6 extensions (zero-initialise for legacy v0.1..v0.5 behaviour) ---
    float overscan_zoom;     // >= 1.0 zooms ray frustum inward so rotated UVs stay in [0,1]; <= 1.0 = off
    bool auto_overscan;      // true => compute exact minimum zoom covering all 4 corners
    float max_overscan_zoom; // Optional cap for auto_overscan (<= 1.0 => default 1.08f)

    // --- v0.7 extensions (zero-initialise for legacy behaviour) ---
    // Depth cutoff in view-space meters (requires depth_in != NULL): pixels with
    // view_z <= foreground_lock_depth_m (e.g. a 3rd-person avatar or 1st-person
    // viewmodel) remain 100% screen-anchored while the background warps cleanly.
    float foreground_lock_depth_m;

    // --- v0.9 extensions (zero-initialise for legacy behaviour) ---
    // When true, foreground_lock_depth_m <= 0 and depth_in != NULL, the encoder
    // automatically pulls the latest GPU-estimated foreground cutoff from the MV
    // estimator and decodes it with this frame's near/far/depth encoding.
    bool auto_foreground_lock;

    // --- v1.0 extensions (zero-initialise for legacy behaviour) ---
    // MV+Depth character-only foreground lock. When mv_in is bound, a near
    // pixel (z <= fg_lock_depth_m) is locked only if its screen-space motion
    // is below fg_static_mv_max_px, so a screen-anchored 3rd-person character
    // anchors while the moving near road/ground warps continuously.
    float mv_scale_x;          // Raw mv_in.x -> normalized UV delta (matching observe_mv_async)
    float mv_scale_y;          // Raw mv_in.y -> normalized UV delta
    float fg_static_mv_max_px; // Static speed ceiling in px/frame; <= 0 => auto-derived

    // --- v1.4 extensions (zero-initialise for legacy v1.3 behaviour) ---
    float delta_roll_rad;        // Screen roll around +Z optical axis in radians (0 = no roll)
    bool enable_reticle_overlay; // Render reactive center reticle inside reflex_frame_warp after UI/warp
    float reticle_pulse;         // [0, 1] trigger-fire contraction/highlight intensity
    float reticle_radius_px;     // Optional crosshair gap/radius in pixels; <= 0 => default 6.0f
} MetalReflexWarpParams;

// v1.4: Anticipatory action-warp configuration (all zero-safe; <= 0 selects defaults).
typedef struct MetalReflexActionConfig {
    bool enable_steering_lean;    // Derivative-driven anticipation on LS lateral deflection
    bool enable_trigger_kick;     // Crisp micro-pitch + FOV punch on LT+RT rising edge
    bool enable_reticle_overlay;  // Show reactive center reticle while aiming (LT > 0.5)
    float max_steer_yaw_deg;      // Default 0.35 deg (<= 0 => default)
    float max_steer_roll_deg;     // Default 0.25 deg (<= 0 => default)
    float trigger_kick_pitch_deg; // Default 0.18 deg (<= 0 => default)
    float trigger_fov_punch;      // Default 0.004 (0.4% zoom pulse; <= 0 => default)
    float decay_tau_ms;           // Exponential decay time constant; default 28.0 ms (<= 0 => default)
    float trigger_threshold;      // RT rising-edge threshold; default 0.22 (<= 0 => default)
    float aim_threshold;          // LT aim gate; default 0.45 (<= 0 => default)
    float trigger_cooldown_ms;    // Min time between trigger kicks; default 75.0 ms (<= 0 => default)
} MetalReflexActionConfig;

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

    // --- v0.5 extensions: online camera-gain auto-calibration ---
    float learned_gain_yaw;      // rad/s per unit input (signed), e.g. -2.4 for inverted X
    float learned_gain_pitch;    // rad/s per unit input (signed)
    float camera_gain_confidence; // [0, 1]; 0 until calibrated, scales continuous warps

    // --- v0.6 extensions: relative-delta calibrator + lead-buffer telemetry ---
    float mouse_rad_per_count_x;
    float mouse_rad_per_count_y;
    uint32_t mouse_calib_samples;
    bool mouse_calib_locked;
    float current_overscan_zoom;

    // --- v0.8 extensions: automatic foreground-lock depth suggestion ---
    float suggested_fg_lock_ndc;     // NDC depth cutoff suggested by the MV estimator (0 = none)
    float suggested_fg_lock_depth_m; // View-space meters cutoff decoded via helper (0 = none)

    // --- v1.3 extensions: online nonlinear gamepad stick response curve ---
    float learned_stick_gamma;    // Stick response exponent in [1.0, 2.6] (1.0 = linear)
    float learned_stick_deadzone; // Stick deadzone in [0.0, 0.16] (0.0 = none)

    // --- v1.4 extensions: action-warp telemetry + late-latch input-read offset ---
    double ema_input_read_offset_ms; // Smoothed mark_sim_start -> mark_input_read offset
    uint64_t action_kicks_triggered; // Total anticipatory trigger kicks emitted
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

// v1.4: Mark the instant live input is actually read (after mark_sim_start, same
// frame, < 50 ms). Tracks ema_input_read_offset_ms and lets sleep() advance its
// wake target slightly only once this has been called.
void metal_reflex_mark_input_read(MetalReflexContext *ctx);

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

// Reflex 2 v1.0: MV+Depth character-only foreground lock.
// - mv_in: optional id<MTLTexture> screen-space motion vectors (RG32Float/RG16Float,
//   formatted as configured in the engine and scaled by params->mv_scale_x/y).
//   NULL => legacy depth-only behaviour. When non-NULL, near pixels (z <= cutoff)
//   lock only if their motion magnitude is <= fg_static_mv_max_px, keeping road/
//   ground planes warping continuously with zero depth-contour tearing.
bool metal_reflex_encode_frame_warp_mv(
    MetalReflexContext *ctx,
    void *mtl_command_buffer,
    void *color_in,  // id<MTLTexture>
    void *depth_in,  // optional id<MTLTexture> (R32Float), may be NULL
    void *mv_in,     // optional id<MTLTexture> motion vectors, may be NULL
    void *ui_in,     // optional id<MTLTexture>, may be NULL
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

// --- v0.5: GPU camera-motion estimator from motion vectors ---
// The kernel reflex_estimate_camera_mv samples a 32x18 strided grid from mv_tex
// (RG32Float: xy = previous_uv - current_uv, multiplied by mv_scale_x/y to get UV
// units) and computes the trimmed mean background screen-space UV shift plus the
// FOV-exact per-sample rotation, rejecting near-foreground depths when a depth
// texture is supplied (depth_reversed_z selects reversed-Z decoding).
//
// Synchronous helper: encodes the estimator onto mtl_command_buffer, commits it,
// waits for completion and returns the measured camera rotation. Never use this on
// a live render thread if a stall is unacceptable; prefer observe_mv_async + poll.
bool metal_reflex_measure_camera_from_mv(
    MetalReflexContext *ctx,
    void *mtl_command_buffer, // fresh id<MTLCommandBuffer>; committed and waited on by this helper
    void *mv_tex,             // id<MTLTexture> RG32Float (or RG16Float) motion vectors
    void *optional_depth_tex, // optional id<MTLTexture> R32Float depth (NULL disables depth rejection)
    uint32_t width, uint32_t height,
    float mv_scale_x, float mv_scale_y,
    float fov_y_rad, float aspect,
    bool depth_reversed_z,
    float *out_yaw_rad,
    float *out_pitch_rad
);

// Non-blocking live path: encodes the estimator into the caller's command buffer
// (quad-buffered shared readback ring) and returns immediately. The completion
// handler stores the measured camera pose; poll it with
// metal_reflex_poll_observed_camera(). Returns false if no ring slot is free or
// the input is invalid.
bool metal_reflex_observe_mv_async(
    MetalReflexContext *ctx,
    void *mtl_command_buffer,
    void *mv_tex,
    void *optional_depth_tex,
    uint32_t width, uint32_t height,
    float mv_scale_x, float mv_scale_y,
    float fov_y_rad, float aspect,
    bool depth_reversed_z
);

// Non-blocking poll: returns true and writes the latest completed measured camera
// rotation if a new observation arrived since the previous poll.
bool metal_reflex_poll_observed_camera(
    MetalReflexContext *ctx,
    float *out_yaw_rad,
    float *out_pitch_rad
);

// --- v0.5: online camera-gain calibrator + continuous late-latch warp ---
// Feed one observed (input, measured camera rotation over frame_dt_s) pair.
// Learns signed gain_yaw/gain_pitch in rad/s per unit input via robust damped EMA,
// ignoring deadzone inputs, zero-rotation menus and camera-cut outliers.
void metal_reflex_feed_camera_observation(
    MetalReflexContext *ctx,
    float input_x,
    float input_y,
    float measured_yaw_rad,
    float measured_pitch_rad,
    double frame_dt_s
);

// Record timestamped live input (e.g. 250-1000 Hz gamepad/mouse polling) into the
// context's smooth timestamped input ring for continuous integration.
void metal_reflex_record_live_input(
    MetalReflexContext *ctx,
    float input_x,
    float input_y,
    double now_s
);

// Compute a strictly continuous, monotonic late-latch camera warp for both MFG
// intermediate frames (t=0.25/0.50/0.75) and real frames (t=1.0). Integrates the
// learned angular velocity over [frame_render_time_s, present_time_s], scales by
// camera_gain_confidence and smoothly saturates at +/- 3.5 degrees. Fills
// out_params for metal_reflex_encode_frame_warp_ex().
bool metal_reflex_compute_continuous_warp(
    MetalReflexContext *ctx,
    double frame_render_time_s,
    double present_time_s,
    uint32_t width, uint32_t height,
    float fov_y_rad, float aspect,
    MetalReflexWarpParams *out_params
);

// --- v0.6: relative-delta (mouse) ingestion + zero-jitter lead-buffer warp ---
// Record a high-frequency raw relative pointer delta (e.g. 1000 Hz mouse deltaX/deltaY).
void metal_reflex_record_relative_delta(
    MetalReflexContext *ctx,
    double dx,
    double dy,
    double now_s
);

// Notify the controller when a real frame's GPU-measured camera rotation arrives
// (typically from metal_reflex_poll_observed_camera). Updates the sign-locked,
// delay-aligned relative-delta calibrator and arms the realized per-frame drain
// so the complementary lead buffer stays continuous across real-frame boundaries.
void metal_reflex_on_real_frame_observed(
    MetalReflexContext *ctx,
    float observed_yaw_rad,
    float observed_pitch_rad,
    double frame_dt_s
);

// Compute a strictly continuous, zero-jitter late-latch warp using the v0.6
// complementary lead-buffer control law (incremental live mouse/stick impulse
// minus per-subframe realized rotation drain) with smoothed fast-attack /
// slow-release overscan zoom so rotated edges never show stretched border strips.
// sub_frames_per_real: total presented frames per real frame (e.g. 4 for x4 MFG, 1 for native).
bool metal_reflex_compute_lead_warp(
    MetalReflexContext *ctx,
    uint32_t sub_frames_per_real,
    double now_s,
    uint32_t width, uint32_t height,
    float fov_y_rad, float aspect,
    MetalReflexWarpParams *out_params
);

// Pure helper: exact minimum uniform overscan zoom (>= 1.0) guaranteeing all 4
// rotated viewport corners stay inside [0, 1]^2 (capped at max_zoom).
float metal_reflex_compute_required_overscan(
    float delta_yaw_rad,
    float delta_pitch_rad,
    float fov_y_rad,
    float aspect,
    float max_zoom
);

// --- v0.8: zero-latency coupled extrapolation residual warp ---
// Pairs with zero-holdback multi-frame extrapolation (x2..x10): real frame N is
// shown at t = 0 and extrapolated subframes predict alpha * extrap_obs beyond it.
// The exact residual correction is
//     residual = live_delta_since_real_N - alpha * extrap_obs
// where alpha is the subframe lead since real frame N in real-frame periods
// (e.g. k / 10 for x10). In steady camera motion residual == 0 (no unnecessary
// distortion); sudden stops, flicks and reversals are corrected in one subframe.
// The result is smoothly clamped with tanh (+/- 2.0 deg) and paired with the
// exact required overscan zoom for the corrected rotation.
typedef struct MetalReflexExtrapWarpInput {
    uint32_t width;
    uint32_t height;
    float fov_y_rad;
    float aspect;
    float alpha;                // Subframe lead in real-frame periods (0..1 for x10: k/10)
    float delta_yaw_rad;        // Live camera yaw delta since real frame N (explicit mode)
    float delta_pitch_rad;      // Live camera pitch delta since real frame N (explicit mode)
    float extrap_obs_yaw_rad;   // Previous real frame's observed camera yaw delta
    float extrap_obs_pitch_rad; // Previous real frame's observed camera pitch delta
    float delta_pos[3];         // Optional live translation delta since real frame N
    float extrap_obs_pos[3];    // Optional previous real frame observed translation
    float near_plane;           // Used when has_depth == true
    float far_plane;
    bool depth_reversed_z;
    bool has_depth;
    float foreground_lock_depth_m; // Optional v0.7/v0.8 foreground lock passthrough
    float max_overscan_zoom;       // Optional cap (<= 1.0 => exact up to 1.25x)
    bool use_context_input;     // true => derive live delta from ctx input rings
    double frame_render_time_s; // Real frame N render time (context mode)
    double present_time_s;      // Subframe present time (context mode)
} MetalReflexExtrapWarpInput;

// Compute Reflex 2 residual-warp parameters for an extrapolated subframe.
// When input->use_context_input is true, live_delta_since_real_N is integrated
// from ctx's calibrated timestamped live-input ring plus relative pointer delta
// ring over [frame_render_time_s, present_time_s] (ctx must be non-NULL).
// Returns false on invalid input.
bool metal_reflex_compute_extrap_residual_warp(
    MetalReflexContext *ctx,
    const MetalReflexExtrapWarpInput *input,
    MetalReflexWarpParams *out_params
);

// Decode the latest MV-estimator automatic foreground-lock suggestion into
// view-space meters for the given depth planes/encoding. Returns 0.0f when no
// distinct central foreground character cluster exists. When a cluster is
// detected the returned cutoff sits slightly behind the central character
// (about 1.25 * char_z, clamped to [1.5 m, 8.0 m]).
float metal_reflex_get_suggested_fg_lock_depth(
    MetalReflexContext *ctx,
    float near_plane,
    float far_plane,
    bool depth_reversed_z
);

// --- v1.4: Anticipatory action-warp (steering lean + aim/trigger kick + reticle) ---
// All zero-safe: a never-configured context has every action flag disabled and
// apply_action_warp is a bit-exact no-op.
void metal_reflex_set_action_config(MetalReflexContext *ctx, const MetalReflexActionConfig *cfg);
void metal_reflex_record_action(
    MetalReflexContext *ctx,
    float left_stick_x,
    float left_stick_y,
    float left_trigger,
    float right_trigger,
    uint32_t buttons_mask,
    double now_s
);
void metal_reflex_apply_action_warp(
    MetalReflexContext *ctx,
    double now_s,
    MetalReflexWarpParams *inout_params
);

void metal_reflex_get_stats(const MetalReflexContext *ctx, MetalReflexStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif // METAL_REFLEX_H
