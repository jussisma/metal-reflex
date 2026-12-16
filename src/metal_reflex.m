#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_reflex.h"
#include <mach/mach_time.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__has_include)
#  if __has_include("reflex_shader_embed.h")
#    include "reflex_shader_embed.h"
#    define METAL_REFLEX_HAS_EMBEDDED_SHADER 1
#  endif
#endif

typedef struct ReflexWarpUniforms {
    uint32_t width;
    uint32_t height;
    float delta_yaw_rad;
    float delta_pitch_rad;
    float tan_half_fov_x;
    float tan_half_fov_y;
    float delta_pos_x;
    float delta_pos_y;
    float delta_pos_z;
    float near_plane;
    float far_plane;
    uint32_t depth_reversed_z;
    uint32_t has_depth;
    uint32_t has_ui;
    float inv_zoom;
    float fg_lock_depth_m;
    // v1.0: MV+Depth character-only foreground lock.
    uint32_t has_mv;
    float mv_scale_x;
    float mv_scale_y;
    float fg_static_mv_max_px;
    // v1.1: host-precomputed trig, inverse tangents, raw-NDC fg cutoff and
    // squared static-MV ceiling (zero per-pixel trig / divisions / sqrt).
    float cos_yaw;
    float sin_yaw;
    float cos_pitch;
    float sin_pitch;
    float inv_tan_x;
    float inv_tan_y;
    float fg_lock_ndc;
    float fg_static_mv_max_px_sq;
    uint32_t has_translation;
    float depth_c0;
    float depth_c1;
    float depth_fn;
    // v1.4: screen roll + reactive reticle overlay.
    float cos_roll;
    float sin_roll;
    float reticle_pulse;
    float reticle_radius_px;
    uint32_t has_roll;
    uint32_t _pad_v14[3];
} ReflexWarpUniforms;

_Static_assert(sizeof(ReflexWarpUniforms) == 160, "shader uniform layout must stay 160 bytes (16-byte aligned)");

typedef struct ReflexMvUniforms {
    uint32_t width;
    uint32_t height;
    uint32_t grid_cols;
    uint32_t grid_rows;
    float mv_scale_x;
    float mv_scale_y;
    float fov_y_rad;
    float aspect;
    uint32_t has_depth;
    uint32_t depth_reversed_z;
    float tan_half_fov_x;
    float tan_half_fov_y;
} ReflexMvUniforms;

typedef struct ReflexMvResult {
    float mean_du;
    float mean_dv;
    float mean_yaw_rad;
    float mean_pitch_rad;
    float valid_fraction;
    uint32_t valid_count;
    uint32_t total_count;
    float center_nearness_p80;
    float suggested_fg_lock_ndc;
    uint32_t pad0;
} ReflexMvResult;

_Static_assert(sizeof(ReflexMvUniforms) == 48, "MV estimator uniform layout must match MSL");
_Static_assert(sizeof(ReflexMvResult) == 40, "MV estimator result layout must match MSL");

static float reflex_compute_required_overscan_roll(
    float delta_yaw_rad, float delta_pitch_rad, float delta_roll_rad,
    float fov_y_rad, float aspect, float max_zoom
);
static float reflex_decode_depth_ndc_host(
    float d, float n, float f, bool reversed
);
static float reflex_encode_depth_ndc_host(
    float z, float n, float f, bool reversed
);

#define REFLEX_WINDOW METAL_REFLEX_ROLLING_WINDOW
#define REFLEX_LATENCY_WINDOW METAL_REFLEX_LATENCY_WINDOW
#define REFLEX_INPUT_RING 512
#define REFLEX_MV_RING 8
#define REFLEX_MV_GRID_COLS 32u
#define REFLEX_MV_GRID_ROWS 18u
#define REFLEX_GAIN_DEADZONE 0.08f
#define REFLEX_GAIN_MIN_ANG_VEL 0.05f
#define REFLEX_GAIN_MAX_ANG_VEL 20.0f
#define REFLEX_GAIN_EMA_ALPHA 0.25
#define REFLEX_MAX_WARP_RAD (3.5 * M_PI / 180.0)
#define REFLEX_STICK_RING 32
#define REFLEX_WARP_PSO_VARIANTS 64
#define REFLEX_STICK_GAMMA_MIN 1.0f
#define REFLEX_STICK_GAMMA_MAX 2.6f
#define REFLEX_STICK_DZ_MAX 0.16f
#define REFLEX_ACTION_DEFAULT_STEER_YAW_DEG 0.35f
#define REFLEX_ACTION_DEFAULT_STEER_ROLL_DEG 0.25f
#define REFLEX_ACTION_DEFAULT_KICK_PITCH_DEG 0.18f
#define REFLEX_ACTION_DEFAULT_FOV_PUNCH 0.004f
#define REFLEX_ACTION_DEFAULT_DECAY_TAU_MS 28.0f
#define REFLEX_ACTION_DEFAULT_TRIGGER_THR 0.22f
#define REFLEX_ACTION_DEFAULT_AIM_THR 0.45f
#define REFLEX_ACTION_DEFAULT_KICK_COOLDOWN_MS 75.0f

typedef struct ReflexStickSample {
    float s;       // Signed stick input
    float omega;   // Signed observed angular velocity (rad/s)
    uint8_t axis;  // 0 = yaw/x, 1 = pitch/y
} ReflexStickSample;

typedef struct ReflexInputSample {
    double t;
    float x;
    float y;
} ReflexInputSample;

typedef struct ReflexRelSample {
    double t;
    double ax;
    double ay;
} ReflexRelSample;

struct MetalReflexContext {
    id<MTLDevice> device;
    id<MTLSharedEvent> gpu_event;
    id<MTLLibrary> warp_lib;
    id<MTLComputePipelineState> pso_warp;
    id<MTLComputePipelineState> pso_warp_variants[REFLEX_WARP_PSO_VARIANTS];
    id<MTLComputePipelineState> pso_mv;
    id<MTLBuffer> mv_result_buffers[REFLEX_MV_RING];
    bool mv_slot_pending[REFLEX_MV_RING];
    uint32_t mv_ring_head;
    id<MTLTexture> dummy_depth;
    id<MTLTexture> dummy_mv;
    id<MTLTexture> dummy_ui;
    MetalReflexConfig config;
    MetalReflexMode mode;
    pthread_mutex_t lock;

    uint64_t next_signal;
    uint64_t last_sim_start_ns;
    uint64_t pending_sim_start_ns;
    uint64_t last_submit_ns;
    uint64_t last_frame_start_ns;
    uint64_t predicted_gpu_end_ns;
    uint32_t gpu_outstanding;

    double ema_cpu_sim_ms;
    double ema_gpu_ms;
    double p90_cpu_sim_ms;
    double p90_gpu_ms;
    double cpu_window[REFLEX_WINDOW];
    double gpu_window[REFLEX_WINDOW];
    uint32_t cpu_window_count;
    uint32_t gpu_window_count;
    uint32_t cpu_window_pos;
    uint32_t gpu_window_pos;

    double latency_window[REFLEX_LATENCY_WINDOW];
    uint32_t latency_window_count;
    uint32_t latency_window_pos;
    double p50_latency_ms;
    double p95_latency_ms;
    double p99_latency_ms;
    double min_latency_ms;

    uint64_t last_frame_interval_ns;
    double ema_frame_interval_ms;
    double boost_level; // 0..1 dynamic safety-margin tightening during input bursts

    double last_sleep_ms;
    double last_input_to_submit_ms;
    double last_submit_to_gpu_done_ms;
    double last_input_to_gpu_done_ms;
    uint64_t frames_paced;
    uint64_t frames_warped;

    // v0.5: async observed camera from GPU MV estimator.
    float observed_yaw_rad;
    float observed_pitch_rad;
    uint64_t observed_generation;
    uint64_t polled_generation;

    // v0.5: online camera-gain auto-calibrator.
    double learned_gain_yaw;
    double learned_gain_pitch;
    double camera_gain_confidence;
    uint32_t camera_gain_samples_yaw;
    uint32_t camera_gain_samples_pitch;

    // v1.3: online nonlinear gamepad stick response curve (deadzone + gamma).
    float stick_gamma;
    float stick_deadzone;
    ReflexStickSample stick_ring[REFLEX_STICK_RING];
    uint32_t stick_ring_head;
    uint32_t stick_ring_count;

    // v0.5: timestamped high-frequency live input ring.
    ReflexInputSample input_ring[REFLEX_INPUT_RING];
    uint32_t input_ring_head;
    uint32_t input_ring_count;

    // v0.6: relative-delta (mouse) ingestion, delay-aligned sign-locked calibrator,
    // complementary zero-jitter lead buffer and smoothed overscan envelope.
    double rel_accum_x;
    double rel_accum_y;
    double rel_last_consumed_x;
    double rel_last_consumed_y;
    double rel_last_move_s;
    double rel_hist_x[4];
    double rel_hist_y[4];
    uint32_t rel_hist_idx;
    double mouse_rad_per_count_x;
    double mouse_rad_per_count_y;
    uint32_t mouse_calib_samples;
    bool mouse_calib_locked;
    int32_t mouse_sign_votes_x;
    int32_t mouse_sign_votes_y;

    double lead_yaw_rad;
    double lead_pitch_rad;
    double smooth_warp_yaw_rad;
    double smooth_warp_pitch_rad;
    double rel_vel_x;
    double rel_vel_y;
    double obs_rem_yaw_rad;
    double obs_rem_pitch_rad;
    double last_obs_yaw_rad;
    double last_obs_pitch_rad;
    double last_lead_eval_s;

    double smooth_overscan_zoom;
    double overscan_hold_until_s;
    bool warp_idle_tracking;
    double warp_idle_since_s;

    // v0.8: timestamped relative-delta ring for context-driven extrapolation.
    ReflexRelSample rel_ring[REFLEX_INPUT_RING];
    uint32_t rel_ring_head;
    uint32_t rel_ring_count;

    // v0.8: automatic foreground-lock suggestion from the MV estimator.
    float suggested_fg_lock_ndc_raw;
    float suggested_fg_lock_ndc_smooth;
    float suggested_fg_lock_ndc;
    float suggested_fg_lock_depth_m;
    float fg_decode_near;
    float fg_decode_far;
    bool fg_decode_reversed;
    bool fg_decode_planes_valid;

    // v1.4: anticipatory action-warp state (steering lean + trigger kick + reticle).
    MetalReflexActionConfig action_cfg;
    bool action_rt_armed;
    bool action_has_record_s;
    bool action_has_eval_s;
    bool action_has_kick_s;
    double action_last_record_s;
    double action_last_eval_s;
    double action_last_kick_s;
    float action_ls_x_ema;
    float action_left_trigger;
    float action_right_trigger;
    uint32_t action_buttons_mask;
    float action_yaw_rad;
    float action_pitch_rad;
    float action_roll_rad;
    float action_fov_punch;
    float action_reticle_pulse;
    uint64_t action_kicks_triggered;

    // v1.4: Reflex 1 late-latching input-read alignment telemetry.
    double ema_input_read_offset_ms;
    bool input_read_seen;
};

static MetalReflexActionConfig reflex_default_action_config(void) {
    MetalReflexActionConfig c;
    memset(&c, 0, sizeof(c));
    c.max_steer_yaw_deg = REFLEX_ACTION_DEFAULT_STEER_YAW_DEG;
    c.max_steer_roll_deg = REFLEX_ACTION_DEFAULT_STEER_ROLL_DEG;
    c.trigger_kick_pitch_deg = REFLEX_ACTION_DEFAULT_KICK_PITCH_DEG;
    c.trigger_fov_punch = REFLEX_ACTION_DEFAULT_FOV_PUNCH;
    c.decay_tau_ms = REFLEX_ACTION_DEFAULT_DECAY_TAU_MS;
    c.trigger_threshold = REFLEX_ACTION_DEFAULT_TRIGGER_THR;
    c.aim_threshold = REFLEX_ACTION_DEFAULT_AIM_THR;
    c.trigger_cooldown_ms = REFLEX_ACTION_DEFAULT_KICK_COOLDOWN_MS;
    return c;
}

static MetalReflexActionConfig reflex_sanitize_action_config(MetalReflexActionConfig c) {
    if (!isfinite(c.max_steer_yaw_deg) || c.max_steer_yaw_deg <= 0.0f) {
        c.max_steer_yaw_deg = REFLEX_ACTION_DEFAULT_STEER_YAW_DEG;
    }
    if (!isfinite(c.max_steer_roll_deg) || c.max_steer_roll_deg <= 0.0f) {
        c.max_steer_roll_deg = REFLEX_ACTION_DEFAULT_STEER_ROLL_DEG;
    }
    if (!isfinite(c.trigger_kick_pitch_deg) || c.trigger_kick_pitch_deg <= 0.0f) {
        c.trigger_kick_pitch_deg = REFLEX_ACTION_DEFAULT_KICK_PITCH_DEG;
    }
    if (!isfinite(c.trigger_fov_punch) || c.trigger_fov_punch <= 0.0f) {
        c.trigger_fov_punch = REFLEX_ACTION_DEFAULT_FOV_PUNCH;
    }
    if (!isfinite(c.decay_tau_ms) || c.decay_tau_ms <= 0.0f) {
        c.decay_tau_ms = REFLEX_ACTION_DEFAULT_DECAY_TAU_MS;
    }
    if (!isfinite(c.trigger_threshold) || c.trigger_threshold <= 0.0f) {
        c.trigger_threshold = REFLEX_ACTION_DEFAULT_TRIGGER_THR;
    }
    if (!isfinite(c.aim_threshold) || c.aim_threshold <= 0.0f) {
        c.aim_threshold = REFLEX_ACTION_DEFAULT_AIM_THR;
    }
    if (!isfinite(c.trigger_cooldown_ms) || c.trigger_cooldown_ms <= 0.0f) {
        c.trigger_cooldown_ms = REFLEX_ACTION_DEFAULT_KICK_COOLDOWN_MS;
    }
    return c;
}

static uint64_t now_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static void sleep_ms_precise(double ms) {
    if (ms <= 0.05) return;
    uint64_t target = now_ns() + (uint64_t)(ms * 1e6);
    if (ms > 1.2) {
        struct timespec ts;
        double coarse = ms - 0.8;
        ts.tv_sec = (time_t)(coarse / 1000.0);
        ts.tv_nsec = (long)((coarse - ts.tv_sec * 1000.0) * 1e6);
        nanosleep(&ts, NULL);
    }
    while (now_ns() < target) {
        sched_yield();
    }
}

static double compute_percentile_sorted(const double *sorted, uint32_t count, double pct) {
    if (count == 0) return 0.0;
    uint32_t rank = (uint32_t)ceil(pct * (double)count);
    if (rank == 0) rank = 1;
    if (rank > count) rank = count;
    return sorted[rank - 1];
}

static void sort_window(const double *window, uint32_t count, double *sorted) {
    for (uint32_t i = 0; i < count; ++i) sorted[i] = window[i];
    for (uint32_t i = 1; i < count; ++i) {
        double v = sorted[i];
        uint32_t j = i;
        while (j > 0 && sorted[j - 1] > v) {
            sorted[j] = sorted[j - 1];
            --j;
        }
        sorted[j] = v;
    }
}

static double compute_p90(const double *window, uint32_t count) {
    if (count == 0) return 0.0;
    if (count > REFLEX_WINDOW) count = REFLEX_WINDOW;
    double sorted[REFLEX_WINDOW];
    sort_window(window, count, sorted);
    return compute_percentile_sorted(sorted, count, 0.9);
}

// Recompute rolling latency percentiles after pushing a new sample.
static void latency_window_push(MetalReflexContext *ctx, double value) {
    ctx->latency_window[ctx->latency_window_pos] = value;
    ctx->latency_window_pos = (ctx->latency_window_pos + 1) % REFLEX_LATENCY_WINDOW;
    if (ctx->latency_window_count < REFLEX_LATENCY_WINDOW) {
        ctx->latency_window_count += 1;
    }
    double sorted[REFLEX_LATENCY_WINDOW];
    sort_window(ctx->latency_window, ctx->latency_window_count, sorted);
    ctx->p50_latency_ms = compute_percentile_sorted(sorted, ctx->latency_window_count, 0.50);
    ctx->p95_latency_ms = compute_percentile_sorted(sorted, ctx->latency_window_count, 0.95);
    ctx->p99_latency_ms = compute_percentile_sorted(sorted, ctx->latency_window_count, 0.99);
    ctx->min_latency_ms = sorted[0];
}

static double window_push(
    double *window,
    uint32_t *count,
    uint32_t *pos,
    double value
) {
    window[*pos] = value;
    *pos = (*pos + 1) % REFLEX_WINDOW;
    if (*count < REFLEX_WINDOW) *count += 1;
    return compute_p90(window, *count);
}

static NSString *load_warp_shader(void) {
#ifdef METAL_REFLEX_HAS_EMBEDDED_SHADER
    if (metal_reflex_warp_shader_len > 0) {
        NSString *s = [[NSString alloc] initWithBytes:metal_reflex_warp_shader
                                               length:metal_reflex_warp_shader_len
                                             encoding:NSUTF8StringEncoding];
        if (s) return s;
    }
#endif
    NSArray<NSString *> *paths = @[
        @"shaders/reflex_warp.metal",
        @"../shaders/reflex_warp.metal",
    ];
    for (NSString *p in paths) {
        NSString *s = [NSString stringWithContentsOfFile:p encoding:NSUTF8StringEncoding error:nil];
        if (s) return s;
    }
    return nil;
}

static id<MTLTexture> make_dummy_texture(id<MTLDevice> device, MTLPixelFormat format) {
    MTLTextureDescriptor *dd =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:1 height:1 mipmapped:NO];
    dd.usage = MTLTextureUsageShaderRead;
    dd.storageMode = MTLStorageModeShared;
    return [device newTextureWithDescriptor:dd];
}

// v1.3: nonlinear analog stick response curve.
// effective(x) = sign(x) * pow(clamp((|x| - dz) / (1 - dz), 0, 1), gamma)
static inline double reflex_shape_stick_d(double val, double dz, double gamma) {
    if (!isfinite(val)) return 0.0;
    if (dz <= 0.0 && gamma == 1.0) return val;
    const double av = fabs(val);
    if (av <= dz) return 0.0;
    const double denom = fmax(1.0 - dz, 1e-6);
    double u = (av - dz) / denom;
    if (u > 1.0) u = 1.0;
    const double shaped = (gamma == 1.0) ? u : pow(u, gamma);
    return (val < 0.0) ? -shaped : shaped;
}

static inline float reflex_shape_stick(float val, float dz, float gamma) {
    if (dz <= 0.0f && gamma == 1.0f) return val;
    return (float)reflex_shape_stick_d((double)val, (double)dz, (double)gamma);
}

// Must be called with ctx->lock held. Compiles and caches one specialized
// reflex_frame_warp pipeline state for the 6-bit function-constant key:
//   bit0 has_translation, bit1 has_depth, bit2 has_fg_lock, bit3 has_mv,
//   bit4 has_ui, bit5 has_reticle.
static id<MTLComputePipelineState> reflex_make_warp_pso_locked(
    MetalReflexContext *ctx,
    uint32_t key
) {
    if (key >= (uint32_t)REFLEX_WARP_PSO_VARIANTS) return nil;
    id<MTLComputePipelineState> existing = ctx->pso_warp_variants[key];
    if (existing) return existing;
    if (!ctx->warp_lib) return nil;

    MTLFunctionConstantValues *cv = [[MTLFunctionConstantValues alloc] init];
    const bool vals[6] = {
        (key & 1u) != 0u,
        (key & 2u) != 0u,
        (key & 4u) != 0u,
        (key & 8u) != 0u,
        (key & 16u) != 0u,
        (key & 32u) != 0u,
    };
    for (uint32_t i = 0; i < 6u; ++i) {
        [cv setConstantValue:&vals[i] type:MTLDataTypeBool atIndex:i];
    }
    NSError *err = nil;
    id<MTLFunction> fn = [ctx->warp_lib newFunctionWithName:@"reflex_frame_warp"
                                            constantValues:cv
                                                     error:&err];
    if (!fn) {
        fprintf(stderr, "[metal-reflex] warp function specialization error (key=%u): %s\n",
                key, err.localizedDescription.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> pso =
        [ctx->device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[metal-reflex] warp pipeline error (key=%u): %s\n",
                key, err.localizedDescription.UTF8String);
        return nil;
    }
    ctx->pso_warp_variants[key] = pso;
    if (key == 0u) ctx->pso_warp = pso;
    return pso;
}

MetalReflexContext *metal_reflex_create(void *mtl_device, const MetalReflexConfig *config) {
    if (!mtl_device || !config) return NULL;
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
        id<MTLSharedEvent> ev = [device newSharedEvent];
        if (!ev) return NULL;

        MetalReflexContext *ctx = (MetalReflexContext *)calloc(1, sizeof(MetalReflexContext));
        if (!ctx) return NULL;
        ctx->device = device;
        ctx->gpu_event = ev;
        ctx->stick_gamma = 1.0f;
        ctx->stick_deadzone = 0.0f;
        ctx->action_cfg = reflex_default_action_config();
        ctx->action_rt_armed = true;
        pthread_mutex_init(&ctx->lock, NULL);

        if (config->enable_frame_warp) {
            NSError *err = nil;
            NSString *src = load_warp_shader();
            if (!src) {
                fprintf(stderr, "[metal-reflex] missing embedded shader and shaders/reflex_warp.metal\n");
                metal_reflex_destroy(ctx);
                return NULL;
            }
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion3_2;
            id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                fprintf(stderr, "[metal-reflex] MSL compile failed: %s\n", err.localizedDescription.UTF8String);
                metal_reflex_destroy(ctx);
                return NULL;
            }
            ctx->warp_lib = lib;
            // Pre-compile the four hottest runtime variants so first-frame
            // dispatch on the common paths has zero compilation hitch:
            //   rot_only (0), rot_depth_fg (6), rot_depth_fg_mv (14), depth_trans_ui (19).
            static const uint32_t precompile_keys[4] = { 0u, 6u, 14u, 19u };
            for (uint32_t i = 0; i < 4u; ++i) {
                if (!reflex_make_warp_pso_locked(ctx, precompile_keys[i])) {
                    metal_reflex_destroy(ctx);
                    return NULL;
                }
            }
            id<MTLFunction> fn_mv = [lib newFunctionWithName:@"reflex_estimate_camera_mv"];
            id<MTLComputePipelineState> pso_mv =
                [device newComputePipelineStateWithFunction:fn_mv error:&err];
            if (!pso_mv) {
                fprintf(stderr, "[metal-reflex] MV estimator pipeline error: %s\n",
                        err.localizedDescription.UTF8String);
                metal_reflex_destroy(ctx);
                return NULL;
            }
            ctx->pso_mv = pso_mv;
            ctx->dummy_depth = make_dummy_texture(device, MTLPixelFormatR32Float);
            ctx->dummy_mv = make_dummy_texture(device, MTLPixelFormatRG32Float);
            ctx->dummy_ui = make_dummy_texture(device, MTLPixelFormatRGBA8Unorm);
            if (!ctx->dummy_depth || !ctx->dummy_mv || !ctx->dummy_ui) {
                fprintf(stderr, "[metal-reflex] failed to allocate dummy textures\n");
                metal_reflex_destroy(ctx);
                return NULL;
            }
            for (uint32_t i = 0; i < REFLEX_MV_RING; ++i) {
                id<MTLBuffer> buf = [device newBufferWithLength:sizeof(ReflexMvResult)
                                                        options:MTLResourceStorageModeShared];
                if (!buf) {
                    fprintf(stderr, "[metal-reflex] failed to allocate MV readback ring\n");
                    metal_reflex_destroy(ctx);
                    return NULL;
                }
                ctx->mv_result_buffers[i] = buf;
            }
        }
        ctx->config = *config;
        if (ctx->config.max_frames_in_flight == 0) ctx->config.max_frames_in_flight = 1;
        if (ctx->config.ema_alpha <= 0.0 || ctx->config.ema_alpha > 1.0) ctx->config.ema_alpha = 0.25;
        if (ctx->config.safety_margin_ms <= 0.0) ctx->config.safety_margin_ms = 0.75;
        if (!isfinite(ctx->config.target_fps) || ctx->config.target_fps < 0.0) {
            ctx->config.target_fps = 0.0;
        }
        ctx->mode = METAL_REFLEX_MODE_ON;
        return ctx;
    }
}

void metal_reflex_destroy(MetalReflexContext *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        for (uint32_t i = 0; i < (uint32_t)REFLEX_WARP_PSO_VARIANTS; ++i) {
            ctx->pso_warp_variants[i] = nil;
        }
        ctx->pso_warp = nil;
        ctx->warp_lib = nil;
        ctx->pso_mv = nil;
        for (uint32_t i = 0; i < REFLEX_MV_RING; ++i) ctx->mv_result_buffers[i] = nil;
        ctx->dummy_depth = nil;
        ctx->dummy_mv = nil;
        ctx->dummy_ui = nil;
        ctx->gpu_event = nil;
        ctx->device = nil;
        free(ctx);
    }
}

void metal_reflex_sleep(MetalReflexContext *ctx) {
    if (!ctx) return;

    uint64_t wait_val = 0;
    double gpu_ms = 0.0;
    double cpu_ms = 0.0;
    double sleep_target_ms = 0.0;
    double margin = 0.0;
    double period_ms = 0.0;
    uint64_t last_sub = 0;
    uint64_t last_frame = 0;
    uint64_t predicted_gpu_end_ns = 0;
    double input_read_advance_ms = 0.0;

    pthread_mutex_lock(&ctx->lock);
    if (ctx->mode == METAL_REFLEX_MODE_OFF) {
        ctx->last_sleep_ms = 0.0;
        pthread_mutex_unlock(&ctx->lock);
        return;
    }
    uint32_t max_in_flight = ctx->config.max_frames_in_flight;
    if (ctx->mode == METAL_REFLEX_MODE_ULTRA_LOW_LATENCY) {
        // Ultra-low-latency always enforces a single frame in flight.
        max_in_flight = 1;
    }
    if (max_in_flight == 0) max_in_flight = 1;
    if (ctx->next_signal >= max_in_flight) {
        wait_val = ctx->next_signal - max_in_flight + 1;
    }
    // Conservative percentile estimate alongside EMA so transient CPU/GPU spikes
    // don't cause under-sleep and micro-stutter.
    gpu_ms = fmax(ctx->ema_gpu_ms, ctx->p90_gpu_ms);
    cpu_ms = fmax(ctx->ema_cpu_sim_ms, ctx->p90_cpu_sim_ms);
    last_sub = ctx->last_submit_ns;
    last_frame = ctx->last_frame_start_ns;
    predicted_gpu_end_ns = ctx->predicted_gpu_end_ns;
    margin = ctx->config.safety_margin_ms;
    if (ctx->mode == METAL_REFLEX_MODE_ON_PLUS_BOOST) {
        // Start tighter than ON (45%) and dynamically shrink toward 10% of the
        // configured margin during rapid input/frame bursts.
        double boost = ctx->boost_level;
        if (boost < 0.0) boost = 0.0;
        if (boost > 1.0) boost = 1.0;
        margin *= (0.45 - 0.35 * boost);
        if (margin < 0.02) margin = 0.02;
    } else if (ctx->mode == METAL_REFLEX_MODE_ULTRA_LOW_LATENCY) {
        // Fixed tight 0.35 ms headroom, tightened further during rapid bursts while
        // p90+EMA estimates keep the GPU overlap precise.
        double boost = ctx->boost_level;
        if (boost < 0.0) boost = 0.0;
        if (boost > 1.0) boost = 1.0;
        margin = 0.35 * (1.0 - 0.25 * boost);
        if (margin < 0.18) margin = 0.18;
    }
    if (ctx->config.target_fps > 0.0) {
        period_ms = 1000.0 / ctx->config.target_fps;
    }
    // v1.4: Reflex 1 late-latching input-read alignment. Only active after the
    // caller has actually called metal_reflex_mark_input_read at least once.
    if (ctx->input_read_seen &&
        ctx->ema_input_read_offset_ms > 0.2 &&
        ctx->ema_input_read_offset_ms < 0.5 * ctx->ema_cpu_sim_ms) {
        input_read_advance_ms = fmin(ctx->ema_input_read_offset_ms * 0.5, 1.5);
    }
    pthread_mutex_unlock(&ctx->lock);

    // Unified late-latch sleep: compute the adaptive wake deadline first, then
    // sleep so GPU execution overlaps CPU sleep; the hard in-flight cap is
    // enforced after waking so total wait = max(sleep_deadline, gpu_event_done).
    uint64_t t_now = now_ns();
    if (gpu_ms > cpu_ms + margin && last_sub > 0 && predicted_gpu_end_ns > 0) {
        double remaining_gpu = (double)((int64_t)(predicted_gpu_end_ns - t_now)) / 1e6;
        sleep_target_ms = remaining_gpu - cpu_ms - margin;
        if (!(sleep_target_ms > 0.0 && sleep_target_ms < 50.0)) {
            sleep_target_ms = 0.0;
        }
    }

    // Optional target_fps frame pacing, unified in the same sleep.
    if (period_ms > 0.0 && last_frame > 0) {
        uint64_t deadline = last_frame + (uint64_t)(period_ms * 1e6);
        double pace_sleep_ms = ((double)(int64_t)(deadline - t_now)) / 1e6;
        if (pace_sleep_ms > sleep_target_ms) {
            if (pace_sleep_ms > 5000.0) pace_sleep_ms = 5000.0;
            sleep_target_ms = pace_sleep_ms;
        }
    }

    // v1.4: slightly advance the wake target when input-read alignment shows
    // the game consumes input late in the CPU window.
    if (sleep_target_ms > 0.0 && input_read_advance_ms > 0.0) {
        sleep_target_ms -= input_read_advance_ms;
        if (sleep_target_ms < 0.0) sleep_target_ms = 0.0;
    }

    if (sleep_target_ms > 0.0) {
        sleep_ms_precise(sleep_target_ms);
    }

    // Hard cap in-flight frames via MTLSharedEvent.
    if (wait_val > 0) {
        while (ctx->gpu_event.signaledValue < wait_val) {
            sleep_ms_precise(0.05);
        }
    }

    uint64_t frame_start = now_ns();
    pthread_mutex_lock(&ctx->lock);
    if (ctx->last_frame_start_ns > 0 && frame_start > ctx->last_frame_start_ns) {
        double iv_ms = (double)(frame_start - ctx->last_frame_start_ns) / 1e6;
        ctx->last_frame_interval_ns = frame_start - ctx->last_frame_start_ns;
        if (ctx->ema_frame_interval_ms == 0.0) {
            ctx->ema_frame_interval_ms = iv_ms;
        } else {
            ctx->ema_frame_interval_ms =
                ctx->config.ema_alpha * iv_ms + (1.0 - ctx->config.ema_alpha) * ctx->ema_frame_interval_ms;
        }
        // Burst detection: frames arriving much faster than recent cadence
        // (high-frequency input/frame bursts) tighten the boost margin.
        bool rapid = (iv_ms < 8.0) ||
                     (ctx->ema_frame_interval_ms > 0.0 && iv_ms < 0.65 * ctx->ema_frame_interval_ms);
        if (rapid) {
            ctx->boost_level = fmin(1.0, ctx->boost_level + 0.35);
        } else {
            ctx->boost_level *= 0.82;
            if (ctx->boost_level < 0.001) ctx->boost_level = 0.0;
        }
    }
    ctx->last_sleep_ms = sleep_target_ms > 0.0 ? sleep_target_ms : 0.0;
    ctx->last_frame_start_ns = frame_start;
    ctx->frames_paced += 1;
    pthread_mutex_unlock(&ctx->lock);
}

void metal_reflex_mark_sim_start(MetalReflexContext *ctx) {
    if (!ctx) return;
    uint64_t t = now_ns();
    pthread_mutex_lock(&ctx->lock);
    uint64_t prev = ctx->last_sim_start_ns;
    if (prev > 0 && t > prev) {
        double dt_ms = (double)(t - prev) / 1e6;
        // Rapid input bursts (e.g. polling/sim starts at high frequency) keep
        // the boost margin tightened; slow cadence lets it decay back.
        bool rapid = (dt_ms < 8.0) ||
                     (ctx->ema_frame_interval_ms > 0.0 && dt_ms < 0.65 * ctx->ema_frame_interval_ms);
        if (rapid) {
            ctx->boost_level = fmin(1.0, ctx->boost_level + 0.35);
        } else {
            ctx->boost_level *= 0.85;
            if (ctx->boost_level < 0.001) ctx->boost_level = 0.0;
        }
    }
    ctx->last_sim_start_ns = t;
    ctx->pending_sim_start_ns = t;
    pthread_mutex_unlock(&ctx->lock);
}

void metal_reflex_mark_sim_end(MetalReflexContext *ctx) {
    if (!ctx) return;
    uint64_t end_ns = now_ns();
    pthread_mutex_lock(&ctx->lock);
    if (ctx->last_sim_start_ns > 0 && end_ns >= ctx->last_sim_start_ns) {
        double sim_ms = (double)(end_ns - ctx->last_sim_start_ns) / 1e6;
        if (ctx->ema_cpu_sim_ms == 0.0) {
            ctx->ema_cpu_sim_ms = sim_ms;
        } else {
            ctx->ema_cpu_sim_ms =
                ctx->config.ema_alpha * sim_ms + (1.0 - ctx->config.ema_alpha) * ctx->ema_cpu_sim_ms;
        }
        ctx->p90_cpu_sim_ms = window_push(
            ctx->cpu_window, &ctx->cpu_window_count, &ctx->cpu_window_pos, sim_ms);
    }
    pthread_mutex_unlock(&ctx->lock);
}

void metal_reflex_mark_input_read(MetalReflexContext *ctx) {
    if (!ctx) return;
    uint64_t t = now_ns();
    pthread_mutex_lock(&ctx->lock);
    const uint64_t start = ctx->pending_sim_start_ns;
    if (start > 0 && t >= start) {
        const double offset_ms = (double)(t - start) / 1e6;
        if (offset_ms < 50.0) {
            if (!ctx->input_read_seen || ctx->ema_input_read_offset_ms <= 0.0) {
                ctx->ema_input_read_offset_ms = offset_ms;
            } else {
                double alpha = ctx->config.ema_alpha;
                if (!(alpha > 0.0 && alpha <= 1.0)) alpha = 0.25;
                ctx->ema_input_read_offset_ms =
                    alpha * offset_ms + (1.0 - alpha) * ctx->ema_input_read_offset_ms;
            }
            ctx->input_read_seen = true;
        }
    }
    pthread_mutex_unlock(&ctx->lock);
}

void metal_reflex_attach_command_buffer(MetalReflexContext *ctx, void *mtl_command_buffer) {
    if (!ctx || !mtl_command_buffer) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_command_buffer;

        uint64_t submit_ns = now_ns();
        pthread_mutex_lock(&ctx->lock);
        ctx->next_signal += 1;
        uint64_t sig = ctx->next_signal;
        uint64_t sim_start = ctx->pending_sim_start_ns;
        ctx->last_submit_ns = submit_ns;
        double dur_ms = ctx->ema_gpu_ms > 0.0 ? ctx->ema_gpu_ms : ctx->p90_gpu_ms;
        uint64_t dur_ns = (dur_ms > 0.0 && dur_ms < 500.0)
            ? (uint64_t)(dur_ms * 1e6) : 0;
        uint64_t gpu_start_ns = (ctx->gpu_outstanding == 0 || ctx->predicted_gpu_end_ns < submit_ns)
            ? submit_ns : ctx->predicted_gpu_end_ns;
        ctx->predicted_gpu_end_ns = gpu_start_ns + dur_ns;
        ctx->gpu_outstanding += 1;
        if (sim_start > 0 && submit_ns >= sim_start) {
            ctx->last_input_to_submit_ms = (double)(submit_ns - sim_start) / 1e6;
        }
        pthread_mutex_unlock(&ctx->lock);

        [cb encodeSignalEvent:ctx->gpu_event value:sig];
        [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
            uint64_t done_ns = now_ns();
            double gpu_ms = (completed.GPUEndTime - completed.GPUStartTime) * 1000.0;
            pthread_mutex_lock(&ctx->lock);
            if (gpu_ms > 0.0 && gpu_ms < 500.0) {
                if (ctx->ema_gpu_ms == 0.0) {
                    ctx->ema_gpu_ms = gpu_ms;
                } else {
                    ctx->ema_gpu_ms =
                        ctx->config.ema_alpha * gpu_ms + (1.0 - ctx->config.ema_alpha) * ctx->ema_gpu_ms;
                }
                ctx->p90_gpu_ms = window_push(
                    ctx->gpu_window, &ctx->gpu_window_count, &ctx->gpu_window_pos, gpu_ms);
            }
            if (submit_ns > 0 && done_ns >= submit_ns) {
                ctx->last_submit_to_gpu_done_ms = (double)(done_ns - submit_ns) / 1e6;
            }
            if (sim_start > 0 && done_ns >= sim_start) {
                double lat_ms = (double)(done_ns - sim_start) / 1e6;
                ctx->last_input_to_gpu_done_ms = lat_ms;
                latency_window_push(ctx, lat_ms);
            }
            if (ctx->gpu_outstanding > 0) ctx->gpu_outstanding -= 1;
            if (ctx->gpu_outstanding == 0) {
                ctx->predicted_gpu_end_ns = done_ns;
            } else {
                double est_ms = ctx->ema_gpu_ms > 0.0 ? ctx->ema_gpu_ms : ctx->p90_gpu_ms;
                if (est_ms > 0.0 && est_ms < 500.0) {
                    ctx->predicted_gpu_end_ns =
                        done_ns + (uint64_t)((double)ctx->gpu_outstanding * est_ms * 1e6);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
        }];
    }
}

bool metal_reflex_encode_frame_warp_mv(
    MetalReflexContext *ctx,
    void *mtl_command_buffer,
    void *color_in,
    void *depth_in,
    void *mv_in,
    void *ui_in,
    void *color_out,
    const MetalReflexWarpParams *params
) {
    if (!ctx || !ctx->pso_warp || !mtl_command_buffer || !color_in || !color_out || !params) {
        return false;
    }
    if (params->width == 0 || params->height == 0) return false;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_command_buffer;
        id<MTLTexture> color_in_tex = (__bridge id<MTLTexture>)color_in;
        id<MTLTexture> color_out_tex = (__bridge id<MTLTexture>)color_out;

        bool use_depth = (depth_in != NULL) &&
                         isfinite(params->near_plane) && isfinite(params->far_plane) &&
                         params->near_plane > 0.0f && params->far_plane > params->near_plane;
        id<MTLTexture> depth_tex = use_depth
            ? (__bridge id<MTLTexture>)depth_in
            : ctx->dummy_depth;
        bool use_mv = (mv_in != NULL) &&
                      isfinite(params->mv_scale_x) && isfinite(params->mv_scale_y) &&
                      ctx->dummy_mv != nil;
        id<MTLTexture> mv_texture = use_mv
            ? (__bridge id<MTLTexture>)mv_in
            : ctx->dummy_mv;
        bool use_ui = (ui_in != NULL);
        id<MTLTexture> ui_texture = use_ui
            ? (__bridge id<MTLTexture>)ui_in
            : ctx->dummy_ui;

        float tan_y = tanf(params->fov_y_rad * 0.5f);
        float aspect = params->aspect > 0.0f
            ? params->aspect
            : ((float)params->width / (float)params->height);
        float tan_x = tan_y * aspect;
        ReflexWarpUniforms u;
        memset(&u, 0, sizeof(u));
        u.width = params->width;
        u.height = params->height;
        u.delta_yaw_rad = params->delta_yaw_rad;
        u.delta_pitch_rad = params->delta_pitch_rad;
        u.tan_half_fov_x = tan_x;
        u.tan_half_fov_y = tan_y;
        u.delta_pos_x = params->delta_pos[0];
        u.delta_pos_y = params->delta_pos[1];
        u.delta_pos_z = params->delta_pos[2];
        u.near_plane = params->near_plane;
        u.far_plane = params->far_plane;
        u.depth_reversed_z = params->depth_reversed_z ? 1u : 0u;
        u.has_depth = use_depth ? 1u : 0u;
        u.has_ui = use_ui ? 1u : 0u;
        u.cos_yaw = cosf(params->delta_yaw_rad);
        u.sin_yaw = sinf(params->delta_yaw_rad);
        u.cos_pitch = cosf(params->delta_pitch_rad);
        u.sin_pitch = sinf(params->delta_pitch_rad);
        u.inv_tan_x = 1.0f / fmaxf(u.tan_half_fov_x, 1e-6f);
        u.inv_tan_y = 1.0f / fmaxf(u.tan_half_fov_y, 1e-6f);
        u.has_translation =
            (fabsf(u.delta_pos_x) > 1e-6f ||
             fabsf(u.delta_pos_y) > 1e-6f ||
             fabsf(u.delta_pos_z) > 1e-6f) ? 1u : 0u;
        {
            // v1.2: linear depth denominator c0 + c1*d and fn = f*n.
            const float dn = fmaxf(params->near_plane, 1e-5f);
            const float df = fmaxf(params->far_plane, dn + 1e-4f);
            const float drange = df - dn;
            u.depth_fn = df * dn;
            if (params->depth_reversed_z) {
                u.depth_c0 = dn;
                u.depth_c1 = drange;
            } else {
                u.depth_c0 = df;
                u.depth_c1 = -drange;
            }
        }
        // v1.4: screen roll around +Z optical axis + reactive reticle uniforms.
        {
            const bool has_roll = isfinite(params->delta_roll_rad) &&
                                  fabsf(params->delta_roll_rad) > 1e-6f;
            u.has_roll = has_roll ? 1u : 0u;
            u.cos_roll = has_roll ? cosf(params->delta_roll_rad) : 1.0f;
            u.sin_roll = has_roll ? sinf(params->delta_roll_rad) : 0.0f;
            u.reticle_pulse = (isfinite(params->reticle_pulse) && params->reticle_pulse > 0.0f)
                ? fminf(params->reticle_pulse, 1.0f) : 0.0f;
            u.reticle_radius_px = (isfinite(params->reticle_radius_px) &&
                                   params->reticle_radius_px > 0.0f)
                ? params->reticle_radius_px : 6.0f;
        }
        float eff_zoom = (isfinite(params->overscan_zoom) && params->overscan_zoom > 1.0f)
            ? params->overscan_zoom
            : 1.0f;
        if (params->auto_overscan) {
            float cap = (isfinite(params->max_overscan_zoom) && params->max_overscan_zoom > 1.0f)
                ? params->max_overscan_zoom
                : 1.08f;
            const float roll = isfinite(params->delta_roll_rad) ? params->delta_roll_rad : 0.0f;
            float req = reflex_compute_required_overscan_roll(
                params->delta_yaw_rad, params->delta_pitch_rad, roll,
                params->fov_y_rad, aspect, cap);
            if (req > eff_zoom) eff_zoom = req;
        }
        if (eff_zoom > 1.25f) eff_zoom = 1.25f;
        u.inv_zoom = 1.0f / eff_zoom;
        float fg_lock_depth_m = 0.0f;
        if (use_depth && isfinite(params->foreground_lock_depth_m) &&
            params->foreground_lock_depth_m > 0.0f) {
            fg_lock_depth_m = params->foreground_lock_depth_m;
        } else if (use_depth && params->auto_foreground_lock) {
            // v0.9 zero-readback automatic foreground lock: decode the latest
            // GPU MV-estimator suggestion with this frame's exact depth planes.
            pthread_mutex_lock(&ctx->lock);
            const float suggested_ndc = ctx->suggested_fg_lock_ndc;
            pthread_mutex_unlock(&ctx->lock);
            if (isfinite(suggested_ndc) && suggested_ndc > 0.0f) {
                float z = reflex_decode_depth_ndc_host(
                    suggested_ndc, params->near_plane, params->far_plane,
                    params->depth_reversed_z);
                if (isfinite(z) && z > 0.0f) {
                    if (z < 1.5f) z = 1.5f;
                    if (z > 8.0f) z = 8.0f;
                    fg_lock_depth_m = z;
                }
            }
        }
        u.fg_lock_depth_m = fg_lock_depth_m;
        u.fg_lock_ndc = 0.0f;
        if (use_depth && fg_lock_depth_m > 0.0f) {
            const float zn = fmaxf(params->near_plane, 1e-5f);
            const float zf = fmaxf(params->far_plane, zn + 1e-4f);
            const float fn = zf * zn;
            const float range = zf - zn;
            float d_ndc = params->depth_reversed_z
                ? ((fn / fg_lock_depth_m) - zn) / range
                : (zf - (fn / fg_lock_depth_m)) / range;
            if (!isfinite(d_ndc)) d_ndc = 0.0f;
            u.fg_lock_ndc = fminf(fmaxf(d_ndc, 0.0f), 1.0f);
        }

        // v1.0 MV+Depth character-only lock: when mv_in is bound, derive the
        // static-MV ceiling from the camera rotation if the caller passed <= 0.
        float fg_static_mv_max_px = 0.0f;
        if (use_mv) {
            fg_static_mv_max_px = params->fg_static_mv_max_px;
            if (!(isfinite(fg_static_mv_max_px) && fg_static_mv_max_px > 0.0f)) {
                float rot_yaw = isfinite(params->delta_yaw_rad)
                    ? fabsf(params->delta_yaw_rad) : 0.0f;
                float rot_pitch = isfinite(params->delta_pitch_rad)
                    ? fabsf(params->delta_pitch_rad) : 0.0f;
                pthread_mutex_lock(&ctx->lock);
                const float obs_yaw = isfinite(ctx->observed_yaw_rad)
                    ? fabsf(ctx->observed_yaw_rad) : 0.0f;
                const float obs_pitch = isfinite(ctx->observed_pitch_rad)
                    ? fabsf(ctx->observed_pitch_rad) : 0.0f;
                pthread_mutex_unlock(&ctx->lock);
                if (obs_yaw > rot_yaw) rot_yaw = obs_yaw;
                if (obs_pitch > rot_pitch) rot_pitch = obs_pitch;
                const float inv_tx = 1.0f / fmaxf(fabsf(tan_x), 1e-6f);
                const float inv_ty = 1.0f / fmaxf(fabsf(tan_y), 1e-6f);
                const float dx = rot_yaw * (float)params->width * 0.5f * inv_tx;
                const float dy = rot_pitch * (float)params->height * 0.5f * inv_ty;
                const float expected_bg_mv_px = hypotf(dx, dy);
                fg_static_mv_max_px = 0.30f * expected_bg_mv_px;
                if (fg_static_mv_max_px < 2.5f) fg_static_mv_max_px = 2.5f;
                if (fg_static_mv_max_px > 12.0f) fg_static_mv_max_px = 12.0f;
            }
        }
        u.has_mv = use_mv ? 1u : 0u;
        u.mv_scale_x = use_mv ? params->mv_scale_x : 0.0f;
        u.mv_scale_y = use_mv ? params->mv_scale_y : 0.0f;
        u.fg_static_mv_max_px = use_mv ? fg_static_mv_max_px : 0.0f;
        u.fg_static_mv_max_px_sq = use_mv
            ? (fg_static_mv_max_px * fg_static_mv_max_px) : 0.0f;

        // v1.3: select the dead-code-eliminated specialized PSO variant for the
        // active feature mask; lazily compile+cache on first use if not one of
        // the four pre-compiled hot variants.
        const bool k_has_trans = use_depth && (u.has_translation != 0u);
        const bool k_has_depth = use_depth;
        const bool k_has_fg = use_depth && (fg_lock_depth_m > 0.0f);
        const bool k_has_mv = k_has_fg && use_mv;
        const bool k_has_ui = use_ui;
        const bool k_has_reticle = params->enable_reticle_overlay;
        const uint32_t pso_key =
            (k_has_trans ? 1u : 0u) |
            (k_has_depth ? 2u : 0u) |
            (k_has_fg ? 4u : 0u) |
            (k_has_mv ? 8u : 0u) |
            (k_has_ui ? 16u : 0u) |
            (k_has_reticle ? 32u : 0u);
        pthread_mutex_lock(&ctx->lock);
        id<MTLComputePipelineState> pso = ctx->pso_warp_variants[pso_key];
        if (!pso) {
            pso = reflex_make_warp_pso_locked(ctx, pso_key);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (!pso) return false;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setTexture:color_in_tex atIndex:0];
        [enc setTexture:color_out_tex atIndex:1];
        [enc setTexture:depth_tex atIndex:2];
        [enc setTexture:ui_texture atIndex:3];
        [enc setTexture:mv_texture atIndex:4];
        [enc setBytes:&u length:sizeof(u) atIndex:0];
        const NSUInteger tg_x = ((NSUInteger)params->width + 15u) / 16u;
        const NSUInteger tg_y = ((NSUInteger)params->height + 15u) / 16u;
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];

        pthread_mutex_lock(&ctx->lock);
        ctx->frames_warped += 1;
        pthread_mutex_unlock(&ctx->lock);
        return true;
    }
}

bool metal_reflex_encode_frame_warp_ex(
    MetalReflexContext *ctx,
    void *mtl_command_buffer,
    void *color_in,
    void *depth_in,
    void *ui_tex,
    void *color_out,
    const MetalReflexWarpParams *params
) {
    return metal_reflex_encode_frame_warp_mv(
        ctx, mtl_command_buffer, color_in, depth_in, NULL, ui_tex, color_out, params);
}

bool metal_reflex_encode_frame_warp(
    MetalReflexContext *ctx,
    void *mtl_command_buffer,
    void *color_in,
    void *color_out,
    const MetalReflexWarpParams *params
) {
    return metal_reflex_encode_frame_warp_ex(
        ctx, mtl_command_buffer, color_in, NULL, NULL, color_out, params);
}

void metal_reflex_set_mode(MetalReflexContext *ctx, MetalReflexMode mode) {
    if (!ctx) return;
    if (mode != METAL_REFLEX_MODE_OFF &&
        mode != METAL_REFLEX_MODE_ON &&
        mode != METAL_REFLEX_MODE_ON_PLUS_BOOST &&
        mode != METAL_REFLEX_MODE_ULTRA_LOW_LATENCY) {
        mode = METAL_REFLEX_MODE_ON;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->mode = mode;
    pthread_mutex_unlock(&ctx->lock);
}

MetalReflexMode metal_reflex_get_mode(const MetalReflexContext *ctx) {
    if (!ctx) return METAL_REFLEX_MODE_ON;
    MetalReflexContext *mctx = (MetalReflexContext *)ctx;
    pthread_mutex_lock(&mctx->lock);
    MetalReflexMode mode = mctx->mode;
    pthread_mutex_unlock(&mctx->lock);
    return mode;
}

bool metal_reflex_compute_mfg_residual_warp(
    const MetalReflexMfgWarpInput *input,
    MetalReflexWarpParams *out_params
) {
    if (!input || !out_params) return false;
    if (input->width == 0 || input->height == 0) return false;
    if (!isfinite(input->fov_y_rad) || !(input->fov_y_rad > 0.0f)) return false;
    if (!isfinite(input->aspect) || !(input->aspect > 0.0f)) return false;
    if (!isfinite(input->interpolation_t)) return false;
    if (!isfinite(input->delta_yaw_rad) || !isfinite(input->delta_pitch_rad)) return false;
    for (int i = 0; i < 3; ++i) {
        if (!isfinite(input->delta_pos[i])) return false;
    }
    if (input->has_depth) {
        if (!isfinite(input->near_plane) || !isfinite(input->far_plane) ||
            !(input->near_plane > 0.0f) || !(input->far_plane > input->near_plane)) {
            return false;
        }
    }

    float t = input->interpolation_t;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;

    float yaw_delta = input->delta_yaw_rad;
    float pitch_delta = input->delta_pitch_rad;
    if (isfinite(input->time_since_last_real_frame_s) &&
        input->time_since_last_real_frame_s > 0.0f &&
        isfinite(input->angular_vel_yaw_rad_s) &&
        isfinite(input->angular_vel_pitch_rad_s) &&
        (input->angular_vel_yaw_rad_s != 0.0f || input->angular_vel_pitch_rad_s != 0.0f)) {
        yaw_delta = input->angular_vel_yaw_rad_s * input->time_since_last_real_frame_s;
        pitch_delta = input->angular_vel_pitch_rad_s * input->time_since_last_real_frame_s;
    }

    // Generated frame already contains the camera motion up to factor t of the
    // delta since the last real frame; the remaining (1 - t) is applied here.
    const float remaining = 1.0f - t;
    memset(out_params, 0, sizeof(*out_params));
    out_params->width = input->width;
    out_params->height = input->height;
    out_params->delta_yaw_rad = yaw_delta * remaining;
    out_params->delta_pitch_rad = pitch_delta * remaining;
    out_params->fov_y_rad = input->fov_y_rad;
    out_params->aspect = input->aspect;
    out_params->delta_pos[0] = input->delta_pos[0] * remaining;
    out_params->delta_pos[1] = input->delta_pos[1] * remaining;
    out_params->delta_pos[2] = input->delta_pos[2] * remaining;
    out_params->depth_reversed_z = input->depth_reversed_z;
    out_params->near_plane = input->has_depth ? input->near_plane : 0.0f;
    out_params->far_plane = input->has_depth ? input->far_plane : 0.0f;
    return true;
}

// ---------------------------------------------------------------------------
// v0.8: automatic foreground-lock depth decode/encode helpers.
// ---------------------------------------------------------------------------
static float reflex_encode_depth_ndc_host(
    float z, float n, float f, bool reversed
) {
    if (!isfinite(z) || !(z > 0.0f) || !isfinite(n) || !isfinite(f) ||
        !(n > 0.0f) || !(f > n)) {
        return 0.0f;
    }
    const float fn = f * n;
    const float range = f - n;
    const float d = reversed ? (fn / z - n) / range : (f - fn / z) / range;
    return d;
}

static float reflex_decode_depth_ndc_host(
    float d, float n, float f, bool reversed
) {
    if (!isfinite(d) || !isfinite(n) || !isfinite(f) ||
        !(n > 0.0f) || !(f > n)) {
        return 0.0f;
    }
    d = fminf(fmaxf(d, 0.0f), 1.0f);
    const float fn = f * n;
    const float range = f - n;
    float denom = reversed ? (n + d * range) : (f - d * range);
    denom = fmaxf(denom, 1e-6f);
    return fn / denom;
}

// Must be called with ctx->lock held.
// v1.0: asymmetric temporal EMA on the auto foreground-lock suggestion.
// - 0 -> first valid cluster: immediate snap (preserves instant Scene A lock).
// - valid -> valid: alpha = 0.18 EMA removes frame-to-frame ground-plane jitter.
// - valid -> empty scene: immediate reset to 0 (preserves instant Scene B release).
static void reflex_apply_fg_suggestion_locked(MetalReflexContext *ctx, float raw_ndc) {
    ctx->suggested_fg_lock_ndc_raw =
        (isfinite(raw_ndc) && raw_ndc > 0.0f) ? raw_ndc : 0.0f;
    if (!(ctx->suggested_fg_lock_ndc_raw > 0.0f)) {
        ctx->suggested_fg_lock_ndc_smooth = 0.0f;
        ctx->suggested_fg_lock_ndc = 0.0f;
        ctx->suggested_fg_lock_depth_m = 0.0f;
        return;
    }
    const float prev = ctx->suggested_fg_lock_ndc_smooth;
    if (prev > 0.0f) {
        ctx->suggested_fg_lock_ndc_smooth =
            prev + 0.18f * (ctx->suggested_fg_lock_ndc_raw - prev);
    } else {
        ctx->suggested_fg_lock_ndc_smooth = ctx->suggested_fg_lock_ndc_raw;
    }
    const float smoothed = ctx->suggested_fg_lock_ndc_smooth;
    ctx->suggested_fg_lock_ndc = smoothed;
    ctx->suggested_fg_lock_depth_m = 0.0f;
    if (ctx->fg_decode_planes_valid) {
        float z = reflex_decode_depth_ndc_host(
            smoothed, ctx->fg_decode_near,
            ctx->fg_decode_far, ctx->fg_decode_reversed);
        if (isfinite(z) && z > 0.0f) {
            float cut = z;
            if (cut < 1.5f) cut = 1.5f;
            if (cut > 8.0f) cut = 8.0f;
            ctx->suggested_fg_lock_depth_m = cut;
            ctx->suggested_fg_lock_ndc = reflex_encode_depth_ndc_host(
                cut, ctx->fg_decode_near, ctx->fg_decode_far,
                ctx->fg_decode_reversed);
        }
    }
}

// ---------------------------------------------------------------------------
// v0.5: GPU camera-motion estimator from motion vectors.
// ---------------------------------------------------------------------------
static bool encode_mv_kernel(
    MetalReflexContext *ctx,
    id<MTLCommandBuffer> cb,
    id<MTLTexture> mv_tex,
    id<MTLTexture> optional_depth_tex,
    id<MTLBuffer> result_buf,
    uint32_t width,
    uint32_t height,
    float mv_scale_x,
    float mv_scale_y,
    float fov_y_rad,
    float aspect,
    bool depth_reversed_z
) {
    if (!ctx || !ctx->pso_mv || !cb || !mv_tex || !result_buf) return false;
    @autoreleasepool {
        bool use_depth = (optional_depth_tex != nil) && (ctx->dummy_depth != nil);
        id<MTLTexture> depth_binding = use_depth ? optional_depth_tex : ctx->dummy_depth;
        if (!depth_binding) return false;

        uint32_t tex_w = (uint32_t)mv_tex.width;
        uint32_t tex_h = (uint32_t)mv_tex.height;
        uint32_t eff_w = width < tex_w ? width : tex_w;
        uint32_t eff_h = height < tex_h ? height : tex_h;
        if (eff_w == 0 || eff_h == 0) return false;

        ReflexMvUniforms u;
        memset(&u, 0, sizeof(u));
        u.width = eff_w;
        u.height = eff_h;
        u.grid_cols = REFLEX_MV_GRID_COLS;
        u.grid_rows = REFLEX_MV_GRID_ROWS;
        u.mv_scale_x = mv_scale_x;
        u.mv_scale_y = mv_scale_y;
        u.fov_y_rad = fov_y_rad;
        u.aspect = aspect;
        u.has_depth = use_depth ? 1u : 0u;
        u.depth_reversed_z = depth_reversed_z ? 1u : 0u;
        const float tan_y = tanf(fov_y_rad * 0.5f);
        u.tan_half_fov_y = tan_y;
        u.tan_half_fov_x = tan_y * aspect;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_mv];
        [enc setTexture:mv_tex atIndex:0];
        [enc setTexture:depth_binding atIndex:1];
        [enc setBytes:&u length:sizeof(u) atIndex:0];
        [enc setBuffer:result_buf offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(REFLEX_MV_GRID_COLS, REFLEX_MV_GRID_ROWS, 1)];
        [enc endEncoding];
        return true;
    }
}

static void mv_result_to_rotation(
    const ReflexMvResult *r,
    float fov_y_rad,
    float aspect,
    float *out_yaw_rad,
    float *out_pitch_rad
) {
    float tan_y = tanf(fov_y_rad * 0.5f);
    float tan_x = tan_y * aspect;
    float yaw = atanf(2.0f * r->mean_du * tan_x);
    float pitch = atanf(-2.0f * r->mean_dv * tan_y);
    // The kernel also computes the FOV-exact per-sample rotation mean; use it
    // when available so wide-FOV scenes and arbitrary occluders remain exact.
    if (r->valid_count > 0 && isfinite(r->mean_yaw_rad) && isfinite(r->mean_pitch_rad)) {
        yaw = r->mean_yaw_rad;
        pitch = r->mean_pitch_rad;
    }
    *out_yaw_rad = yaw;
    *out_pitch_rad = pitch;
}

static bool mv_inputs_valid(
    const MetalReflexContext *ctx,
    void *mtl_command_buffer,
    void *mv_tex,
    uint32_t width,
    uint32_t height,
    float mv_scale_x,
    float mv_scale_y,
    float fov_y_rad,
    float aspect
) {
    if (!ctx || !ctx->pso_mv || !mtl_command_buffer || !mv_tex) return false;
    if (width == 0 || height == 0) return false;
    if (!isfinite(mv_scale_x) || !isfinite(mv_scale_y)) return false;
    if (!isfinite(fov_y_rad) || !(fov_y_rad > 0.0f)) return false;
    if (!isfinite(aspect) || !(aspect > 0.0f)) return false;
    return true;
}

bool metal_reflex_measure_camera_from_mv(
    MetalReflexContext *ctx,
    void *mtl_command_buffer,
    void *mv_tex,
    void *optional_depth_tex,
    uint32_t width, uint32_t height,
    float mv_scale_x, float mv_scale_y,
    float fov_y_rad, float aspect,
    bool depth_reversed_z,
    float *out_yaw_rad,
    float *out_pitch_rad
) {
    if (!out_yaw_rad || !out_pitch_rad) return false;
    if (!mv_inputs_valid(ctx, mtl_command_buffer, mv_tex, width, height,
                         mv_scale_x, mv_scale_y, fov_y_rad, aspect)) {
        return false;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_command_buffer;
        id<MTLTexture> mv = (__bridge id<MTLTexture>)mv_tex;
        id<MTLTexture> depth = optional_depth_tex
            ? (__bridge id<MTLTexture>)optional_depth_tex
            : nil;
        id<MTLBuffer> result_buf =
            [ctx->device newBufferWithLength:sizeof(ReflexMvResult)
                                     options:MTLResourceStorageModeShared];
        if (!result_buf) return false;
        if (!encode_mv_kernel(ctx, cb, mv, depth, result_buf, width, height,
                              mv_scale_x, mv_scale_y, fov_y_rad, aspect,
                              depth_reversed_z)) {
            return false;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) return false;
        ReflexMvResult r;
        memset(&r, 0, sizeof(r));
        memcpy(&r, result_buf.contents, sizeof(r));
        if (r.total_count == 0) return false;
        mv_result_to_rotation(&r, fov_y_rad, aspect, out_yaw_rad, out_pitch_rad);
        pthread_mutex_lock(&ctx->lock);
        reflex_apply_fg_suggestion_locked(ctx, r.suggested_fg_lock_ndc);
        pthread_mutex_unlock(&ctx->lock);
        return true;
    }
}

bool metal_reflex_observe_mv_async(
    MetalReflexContext *ctx,
    void *mtl_command_buffer,
    void *mv_tex,
    void *optional_depth_tex,
    uint32_t width, uint32_t height,
    float mv_scale_x, float mv_scale_y,
    float fov_y_rad, float aspect,
    bool depth_reversed_z
) {
    if (!mv_inputs_valid(ctx, mtl_command_buffer, mv_tex, width, height,
                         mv_scale_x, mv_scale_y, fov_y_rad, aspect)) {
        return false;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_command_buffer;
        id<MTLTexture> mv = (__bridge id<MTLTexture>)mv_tex;
        id<MTLTexture> depth = optional_depth_tex
            ? (__bridge id<MTLTexture>)optional_depth_tex
            : nil;

        uint32_t slot = REFLEX_MV_RING;
        id<MTLBuffer> buf = nil;
        pthread_mutex_lock(&ctx->lock);
        for (uint32_t k = 0; k < REFLEX_MV_RING; ++k) {
            uint32_t idx = (ctx->mv_ring_head + k) % REFLEX_MV_RING;
            if (!ctx->mv_slot_pending[idx] && ctx->mv_result_buffers[idx]) {
                slot = idx;
                ctx->mv_slot_pending[idx] = true;
                ctx->mv_ring_head = (idx + 1u) % REFLEX_MV_RING;
                buf = ctx->mv_result_buffers[idx];
                break;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        if (slot >= REFLEX_MV_RING || !buf) return false;

        if (!encode_mv_kernel(ctx, cb, mv, depth, buf, width, height,
                              mv_scale_x, mv_scale_y, fov_y_rad, aspect,
                              depth_reversed_z)) {
            pthread_mutex_lock(&ctx->lock);
            ctx->mv_slot_pending[slot] = false;
            pthread_mutex_unlock(&ctx->lock);
            return false;
        }

        [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
            ReflexMvResult r;
            memset(&r, 0, sizeof(r));
            memcpy(&r, buf.contents, sizeof(r));
            bool ok = (completed.status != MTLCommandBufferStatusError) &&
                      (r.total_count > 0);
            float yaw = 0.0f, pitch = 0.0f;
            if (ok) {
                mv_result_to_rotation(&r, fov_y_rad, aspect, &yaw, &pitch);
            }
            pthread_mutex_lock(&ctx->lock);
            if (ok) {
                ctx->observed_yaw_rad = yaw;
                ctx->observed_pitch_rad = pitch;
                ctx->observed_generation += 1;
                reflex_apply_fg_suggestion_locked(ctx, r.suggested_fg_lock_ndc);
            }
            ctx->mv_slot_pending[slot] = false;
            pthread_mutex_unlock(&ctx->lock);
        }];
        return true;
    }
}

bool metal_reflex_poll_observed_camera(
    MetalReflexContext *ctx,
    float *out_yaw_rad,
    float *out_pitch_rad
) {
    if (!ctx || !out_yaw_rad || !out_pitch_rad) return false;
    pthread_mutex_lock(&ctx->lock);
    bool fresh = (ctx->observed_generation != ctx->polled_generation);
    if (fresh) {
        *out_yaw_rad = ctx->observed_yaw_rad;
        *out_pitch_rad = ctx->observed_pitch_rad;
        ctx->polled_generation = ctx->observed_generation;
    }
    pthread_mutex_unlock(&ctx->lock);
    return fresh;
}

// ---------------------------------------------------------------------------
// v0.5: online camera-gain auto-calibration + continuous late-latch warp.
// ---------------------------------------------------------------------------
static bool update_gain_axis(double candidate, double *gain, uint32_t *samples) {
    if (!isfinite(candidate)) return false;
    if (*samples == 0) {
        *gain = candidate;
        *samples = 1;
        return true;
    }
    const double g = *gain;
    const double innovation = candidate - g;
    // Robust coherence gate: reject camera cuts / sensitivity jumps while still
    // allowing genuine drift. Absolute floor handles near-zero learned gains.
    const double gate = fmax(0.6 * fabs(g), 0.75);
    if (fabs(innovation) > gate) return false;
    *gain = g + REFLEX_GAIN_EMA_ALPHA * innovation;
    if (*samples < UINT32_MAX) *samples += 1;
    return true;
}

// v1.3: online nonlinear stick curve estimation helpers.
// Must be called with ctx->lock held.
static void reflex_stick_ring_push_locked(
    MetalReflexContext *ctx,
    float input,
    double ang_vel,
    uint8_t axis
) {
    if (!isfinite(input) || !isfinite(ang_vel)) return;
    if (!(fabsf(input) > 0.05f) || !(fabs(ang_vel) > 0.02)) return;
    if (fabs(ang_vel) > REFLEX_GAIN_MAX_ANG_VEL) return;
    ReflexStickSample *s = &ctx->stick_ring[ctx->stick_ring_head];
    s->s = input;
    s->omega = (float)ang_vel;
    s->axis = axis;
    ctx->stick_ring_head = (ctx->stick_ring_head + 1u) % REFLEX_STICK_RING;
    if (ctx->stick_ring_count < REFLEX_STICK_RING) ctx->stick_ring_count += 1u;
}

// Mean squared relative error across the rolling ring for a candidate (dz, gamma),
// with the multiplicative sensitivity fit independently per axis so axes with
// different learned gains do not confound the shared stick response curve.
static double reflex_stick_eval_mse_locked(
    const MetalReflexContext *ctx,
    double dz,
    double gamma
) {
    const uint32_t count = ctx->stick_ring_count;
    if (count == 0u) return 1e30;
    const uint32_t start =
        (ctx->stick_ring_head + REFLEX_STICK_RING - count) % REFLEX_STICK_RING;
    double sum_a[2] = { 0.0, 0.0 };
    double sum_a2[2] = { 0.0, 0.0 };
    double G[2] = { 0.0, 0.0 };
    for (uint32_t i = 0; i < count; ++i) {
        const ReflexStickSample *e =
            &ctx->stick_ring[(start + i) % REFLEX_STICK_RING];
        const double a = fabs((double)e->s);
        const double w = fabs((double)e->omega);
        if (!(w > 1e-6)) continue;
        const double sh = fabs(reflex_shape_stick_d(a, dz, gamma));
        if (!(sh > 1e-8)) continue;
        const double A = sh / w;
        const uint32_t ax = (e->axis != 0u) ? 1u : 0u;
        sum_a[ax] += A;
        sum_a2[ax] += A * A;
    }
    for (uint32_t ax = 0; ax < 2u; ++ax) {
        if (sum_a2[ax] > 1e-12) G[ax] = sum_a[ax] / sum_a2[ax];
    }
    double mse = 0.0;
    uint32_t total = 0u;
    for (uint32_t i = 0; i < count; ++i) {
        const ReflexStickSample *e =
            &ctx->stick_ring[(start + i) % REFLEX_STICK_RING];
        const double a = fabs((double)e->s);
        const double w = fabs((double)e->omega);
        if (!(w > 1e-6)) continue;
        const double sh = fabs(reflex_shape_stick_d(a, dz, gamma));
        const uint32_t ax = (e->axis != 0u) ? 1u : 0u;
        const double pred_ratio = G[ax] * sh / w;
        const double err = 1.0 - pred_ratio;
        mse += err * err;
        total += 1u;
    }
    return (total > 0u) ? (mse / (double)total) : 1e30;
}

static bool reflex_fit_stick_curve_locked(
    MetalReflexContext *ctx,
    float *out_dz,
    float *out_gamma
) {
    const uint32_t count = ctx->stick_ring_count;
    if (count < 4u) return false;
    const uint32_t start =
        (ctx->stick_ring_head + REFLEX_STICK_RING - count) % REFLEX_STICK_RING;
    bool has_mid = false;
    bool has_high = false;
    for (uint32_t i = 0; i < count; ++i) {
        const float a = fabsf(ctx->stick_ring[(start + i) % REFLEX_STICK_RING].s);
        if (a >= 0.20f && a <= 0.55f) has_mid = true;
        if (a >= 0.70f && a <= 1.00f) has_high = true;
    }
    if (!(has_mid && has_high)) return false;

    const double linear_mse = reflex_stick_eval_mse_locked(ctx, 0.0, 1.0);
    if (!isfinite(linear_mse) || !(linear_mse > 1e-9)) return false;

    static const double dz_candidates[5] = { 0.0, 0.05, 0.08, 0.10, 0.12 };
    double best_mse = linear_mse;
    double best_dz = 0.0;
    double best_gamma = 1.0;

    for (uint32_t ci = 0; ci < 5u; ++ci) {
        const double dz = dz_candidates[ci];
        double lx[REFLEX_STICK_RING];
        double ly[REFLEX_STICK_RING];
        uint8_t ax[REFLEX_STICK_RING];
        double sum_x[2] = { 0.0, 0.0 };
        double sum_y[2] = { 0.0, 0.0 };
        int cnt[2] = { 0, 0 };
        uint32_t n = 0u;
        for (uint32_t i = 0; i < count; ++i) {
            const ReflexStickSample *e =
                &ctx->stick_ring[(start + i) % REFLEX_STICK_RING];
            const double a = fabs((double)e->s);
            const double w = fabs((double)e->omega);
            if (!(a > dz + 1e-3) || !(w > 1e-6)) continue;
            const double ac = (a > 1.0) ? 1.0 : a;
            const double u = (ac - dz) / (1.0 - dz);
            if (!(u > 1e-4)) continue;
            const uint32_t axis = (e->axis != 0u) ? 1u : 0u;
            lx[n] = log(u);
            ly[n] = log(w);
            ax[n] = (uint8_t)axis;
            sum_x[axis] += lx[n];
            sum_y[axis] += ly[n];
            cnt[axis] += 1;
            n += 1u;
        }
        if (n < 2u) continue;
        double mean_x[2] = { 0.0, 0.0 };
        double mean_y[2] = { 0.0, 0.0 };
        for (uint32_t axis = 0u; axis < 2u; ++axis) {
            if (cnt[axis] > 0) {
                mean_x[axis] = sum_x[axis] / (double)cnt[axis];
                mean_y[axis] = sum_y[axis] / (double)cnt[axis];
            }
        }
        double cov = 0.0;
        double var = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            const double dx = lx[i] - mean_x[ax[i]];
            const double dy = ly[i] - mean_y[ax[i]];
            cov += dx * dy;
            var += dx * dx;
        }
        if (!(var > 1e-8)) continue;
        double gamma = cov / var;
        if (gamma < (double)REFLEX_STICK_GAMMA_MIN) gamma = REFLEX_STICK_GAMMA_MIN;
        if (gamma > (double)REFLEX_STICK_GAMMA_MAX) gamma = REFLEX_STICK_GAMMA_MAX;
        const double mse = reflex_stick_eval_mse_locked(ctx, dz, gamma);
        if (isfinite(mse) && mse < best_mse) {
            best_mse = mse;
            best_dz = dz;
            best_gamma = gamma;
        }
    }

    // Only move away from the exact linear model when the nonlinear fit reduces
    // mean squared relative error by >= 25% over linear (gamma=1, dz=0).
    if (!(best_mse <= 0.75 * linear_mse)) return false;
    if (!(best_gamma > 1.001 || best_dz > 1e-4)) return false;
    if (best_dz < 0.0) best_dz = 0.0;
    if (best_dz > (double)REFLEX_STICK_DZ_MAX) best_dz = (double)REFLEX_STICK_DZ_MAX;
    *out_dz = (float)best_dz;
    *out_gamma = (float)best_gamma;
    return true;
}

// Re-estimate per-axis signed sensitivities for the fitted nonlinear curve
// directly from the rolling ring (minimizing relative squared error).
static bool reflex_refit_gains_from_ring_locked(
    MetalReflexContext *ctx,
    float dz,
    float gamma,
    bool *updated_yaw,
    bool *updated_pitch
) {
    const uint32_t count = ctx->stick_ring_count;
    if (count == 0u) return false;
    const uint32_t start =
        (ctx->stick_ring_head + REFLEX_STICK_RING - count) % REFLEX_STICK_RING;
    double sum_a[2] = { 0.0, 0.0 };
    double sum_a2[2] = { 0.0, 0.0 };
    uint32_t n[2] = { 0u, 0u };
    for (uint32_t i = 0; i < count; ++i) {
        const ReflexStickSample *e =
            &ctx->stick_ring[(start + i) % REFLEX_STICK_RING];
        const double sh = reflex_shape_stick_d((double)e->s, (double)dz, (double)gamma);
        const double w = (double)e->omega;
        if (fabs(sh) < 1e-5 || fabs(w) < 1e-5) continue;
        const double A = sh / w;
        const uint32_t ax = (e->axis != 0u) ? 1u : 0u;
        sum_a[ax] += A;
        sum_a2[ax] += A * A;
        n[ax] += 1u;
    }
    bool any = false;
    for (uint32_t ax = 0u; ax < 2u; ++ax) {
        if (n[ax] == 0u || !(sum_a2[ax] > 1e-12)) continue;
        const double G = sum_a[ax] / sum_a2[ax];
        if (!isfinite(G) || fabs(G) < 0.02 || fabs(G) > 100.0) continue;
        if (ax == 0u) {
            ctx->learned_gain_yaw = G;
            if (ctx->camera_gain_samples_yaw < UINT32_MAX) {
                ctx->camera_gain_samples_yaw += 1u;
            }
            *updated_yaw = true;
        } else {
            ctx->learned_gain_pitch = G;
            if (ctx->camera_gain_samples_pitch < UINT32_MAX) {
                ctx->camera_gain_samples_pitch += 1u;
            }
            *updated_pitch = true;
        }
        any = true;
    }
    return any;
}

void metal_reflex_feed_camera_observation(
    MetalReflexContext *ctx,
    float input_x,
    float input_y,
    float measured_yaw_rad,
    float measured_pitch_rad,
    double frame_dt_s
) {
    if (!ctx) return;
    if (!isfinite(input_x) || !isfinite(input_y) ||
        !isfinite(measured_yaw_rad) || !isfinite(measured_pitch_rad)) {
        return;
    }
    if (!isfinite(frame_dt_s) || !(frame_dt_s > 0.0)) return;

    bool updated = false;
    pthread_mutex_lock(&ctx->lock);

    const double yaw_vel = (double)measured_yaw_rad / frame_dt_s;
    const double pitch_vel = (double)measured_pitch_rad / frame_dt_s;
    reflex_stick_ring_push_locked(ctx, input_x, yaw_vel, 0u);
    reflex_stick_ring_push_locked(ctx, input_y, pitch_vel, 1u);

    bool curve_fit_applied = false;
    float fit_dz = 0.0f;
    float fit_gamma = 1.0f;
    if (reflex_fit_stick_curve_locked(ctx, &fit_dz, &fit_gamma)) {
        ctx->stick_deadzone = fit_dz;
        ctx->stick_gamma = fit_gamma;
        bool uy = false;
        bool up = false;
        reflex_refit_gains_from_ring_locked(ctx, fit_dz, fit_gamma, &uy, &up);
        if (uy || up) updated = true;
        curve_fit_applied = true;
    }
    const bool nonlinear =
        (ctx->stick_gamma > REFLEX_STICK_GAMMA_MIN + 1e-4f) ||
        (ctx->stick_deadzone > 1e-4f);

    if (!nonlinear) {
        // Exact legacy linear path (gamma = 1.0, dz = 0.0): bit-identical to
        // v1.2 so existing linear calibration tests keep 0.04% accuracy.
        if (fabsf(input_x) > REFLEX_GAIN_DEADZONE) {
            const double ang_vel = yaw_vel;
            if (isfinite(ang_vel) &&
                fabs(ang_vel) >= REFLEX_GAIN_MIN_ANG_VEL &&
                fabs(ang_vel) <= REFLEX_GAIN_MAX_ANG_VEL) {
                const double cand = ang_vel / (double)input_x;
                if (update_gain_axis(cand, &ctx->learned_gain_yaw,
                                     &ctx->camera_gain_samples_yaw)) {
                    updated = true;
                }
            }
        }
        if (fabsf(input_y) > REFLEX_GAIN_DEADZONE) {
            const double ang_vel = pitch_vel;
            if (isfinite(ang_vel) &&
                fabs(ang_vel) >= REFLEX_GAIN_MIN_ANG_VEL &&
                fabs(ang_vel) <= REFLEX_GAIN_MAX_ANG_VEL) {
                const double cand = ang_vel / (double)input_y;
                if (update_gain_axis(cand, &ctx->learned_gain_pitch,
                                     &ctx->camera_gain_samples_pitch)) {
                    updated = true;
                }
            }
        }
    } else if (!curve_fit_applied) {
        // Nonlinear curve active but ring lacks both deflection bands this frame:
        // keep tracking per-axis gain through the learned response curve.
        if (fabsf(input_x) > REFLEX_GAIN_DEADZONE) {
            const float shaped = reflex_shape_stick(
                input_x, ctx->stick_deadzone, ctx->stick_gamma);
            const double ang_vel = yaw_vel;
            if (fabsf(shaped) > 1e-5f && isfinite(ang_vel) &&
                fabs(ang_vel) >= REFLEX_GAIN_MIN_ANG_VEL &&
                fabs(ang_vel) <= REFLEX_GAIN_MAX_ANG_VEL) {
                const double cand = ang_vel / (double)shaped;
                if (update_gain_axis(cand, &ctx->learned_gain_yaw,
                                     &ctx->camera_gain_samples_yaw)) {
                    updated = true;
                }
            }
        }
        if (fabsf(input_y) > REFLEX_GAIN_DEADZONE) {
            const float shaped = reflex_shape_stick(
                input_y, ctx->stick_deadzone, ctx->stick_gamma);
            const double ang_vel = pitch_vel;
            if (fabsf(shaped) > 1e-5f && isfinite(ang_vel) &&
                fabs(ang_vel) >= REFLEX_GAIN_MIN_ANG_VEL &&
                fabs(ang_vel) <= REFLEX_GAIN_MAX_ANG_VEL) {
                const double cand = ang_vel / (double)shaped;
                if (update_gain_axis(cand, &ctx->learned_gain_pitch,
                                     &ctx->camera_gain_samples_pitch)) {
                    updated = true;
                }
            }
        }
    }
    if (updated) {
        ctx->camera_gain_confidence += 0.15 * (1.0 - ctx->camera_gain_confidence);
        if (ctx->camera_gain_confidence > 1.0) ctx->camera_gain_confidence = 1.0;
        if (ctx->camera_gain_confidence < 0.0) ctx->camera_gain_confidence = 0.0;
    }
    pthread_mutex_unlock(&ctx->lock);
}

void metal_reflex_record_live_input(
    MetalReflexContext *ctx,
    float input_x,
    float input_y,
    double now_s
) {
    if (!ctx || !isfinite(input_x) || !isfinite(input_y) || !isfinite(now_s)) return;
    pthread_mutex_lock(&ctx->lock);
    if (ctx->input_ring_count > 0) {
        uint32_t last_idx =
            (ctx->input_ring_head + REFLEX_INPUT_RING - 1u) % REFLEX_INPUT_RING;
        if (now_s < ctx->input_ring[last_idx].t) {
            pthread_mutex_unlock(&ctx->lock);
            return;
        }
    }
    ctx->input_ring[ctx->input_ring_head].t = now_s;
    ctx->input_ring[ctx->input_ring_head].x = input_x;
    ctx->input_ring[ctx->input_ring_head].y = input_y;
    ctx->input_ring_head = (ctx->input_ring_head + 1u) % REFLEX_INPUT_RING;
    if (ctx->input_ring_count < REFLEX_INPUT_RING) ctx->input_ring_count += 1;
    pthread_mutex_unlock(&ctx->lock);
}

static double integrate_input_locked(
    const MetalReflexContext *ctx,
    double a,
    double b,
    bool x_axis
) {
    if (!(b > a) || ctx->input_ring_count == 0) return 0.0;
    const uint32_t count = ctx->input_ring_count;
    const uint32_t start =
        (ctx->input_ring_head + REFLEX_INPUT_RING - count) % REFLEX_INPUT_RING;
    int active = 0;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t idx = (start + i) % REFLEX_INPUT_RING;
        if (ctx->input_ring[idx].t <= a) active = (int)i;
        else break;
    }
    const float dz = ctx->stick_deadzone;
    const float gamma = ctx->stick_gamma;
    uint32_t aidx = (start + (uint32_t)active) % REFLEX_INPUT_RING;
    double cur_t = a;
    double cur_val = x_axis ? (double)ctx->input_ring[aidx].x
                            : (double)ctx->input_ring[aidx].y;
    cur_val = (double)reflex_shape_stick((float)cur_val, dz, gamma);
    double acc = 0.0;
    for (uint32_t i = (uint32_t)active + 1u; i < count; ++i) {
        uint32_t idx = (start + i) % REFLEX_INPUT_RING;
        const double ti = ctx->input_ring[idx].t;
        if (!(ti > cur_t)) continue;
        if (ti >= b) break;
        acc += cur_val * (ti - cur_t);
        cur_t = ti;
        const double raw_val = x_axis ? (double)ctx->input_ring[idx].x
                                      : (double)ctx->input_ring[idx].y;
        cur_val = (double)reflex_shape_stick((float)raw_val, dz, gamma);
    }
    acc += cur_val * (b - cur_t);
    return acc;
}

static double rel_accum_at_locked(
    const MetalReflexContext *ctx,
    double t,
    bool x_axis
) {
    if (ctx->rel_ring_count == 0u) return 0.0;
    const uint32_t count = ctx->rel_ring_count;
    const uint32_t start =
        (ctx->rel_ring_head + REFLEX_INPUT_RING - count) % REFLEX_INPUT_RING;
    double val = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t idx = (start + i) % REFLEX_INPUT_RING;
        if (ctx->rel_ring[idx].t <= t) {
            val = x_axis ? ctx->rel_ring[idx].ax : ctx->rel_ring[idx].ay;
        } else {
            break;
        }
    }
    return val;
}

bool metal_reflex_compute_continuous_warp(
    MetalReflexContext *ctx,
    double frame_render_time_s,
    double present_time_s,
    uint32_t width, uint32_t height,
    float fov_y_rad, float aspect,
    MetalReflexWarpParams *out_params
) {
    if (!ctx || !out_params) return false;
    if (width == 0 || height == 0) return false;
    if (!isfinite(fov_y_rad) || !(fov_y_rad > 0.0f)) return false;
    if (!isfinite(aspect) || !(aspect > 0.0f)) return false;
    if (!isfinite(frame_render_time_s) || !isfinite(present_time_s)) return false;

    memset(out_params, 0, sizeof(*out_params));
    out_params->width = width;
    out_params->height = height;
    out_params->fov_y_rad = fov_y_rad;
    out_params->aspect = aspect;
    if (!(present_time_s > frame_render_time_s)) return true;

    pthread_mutex_lock(&ctx->lock);
    double gain_yaw = (ctx->camera_gain_samples_yaw > 0) ? ctx->learned_gain_yaw : 0.0;
    double gain_pitch = (ctx->camera_gain_samples_pitch > 0) ? ctx->learned_gain_pitch : 0.0;
    double confidence = ctx->camera_gain_confidence;
    double int_x = 0.0, int_y = 0.0;
    if (gain_yaw != 0.0) {
        int_x = integrate_input_locked(ctx, frame_render_time_s, present_time_s, true);
    }
    if (gain_pitch != 0.0) {
        int_y = integrate_input_locked(ctx, frame_render_time_s, present_time_s, false);
    }
    pthread_mutex_unlock(&ctx->lock);

    if (confidence < 0.0) confidence = 0.0;
    if (confidence > 1.0) confidence = 1.0;

    const double max_warp = REFLEX_MAX_WARP_RAD;
    const double raw_yaw = gain_yaw * int_x;
    const double raw_pitch = gain_pitch * int_y;
    const double yaw = confidence * max_warp * tanh(raw_yaw / max_warp);
    const double pitch = confidence * max_warp * tanh(raw_pitch / max_warp);
    out_params->delta_yaw_rad = (float)yaw;
    out_params->delta_pitch_rad = (float)pitch;
    return true;
}

// ---------------------------------------------------------------------------
// v0.6: Exact corner overscan solver + zero-jitter complementary lead buffer.
// ---------------------------------------------------------------------------
static bool overscan_corners_inside(
    float inv_zoom,
    float delta_yaw_rad,
    float delta_pitch_rad,
    float delta_roll_rad,
    float tan_x,
    float tan_y
) {
    const float cp = cosf(delta_pitch_rad);
    const float sp = sinf(delta_pitch_rad);
    const float cy = cosf(delta_yaw_rad);
    const float sy = sinf(delta_yaw_rad);
    const float cr = cosf(delta_roll_rad);
    const float sr = sinf(delta_roll_rad);
    const float signs[2] = { -1.0f, 1.0f };
    for (int iy = 0; iy < 2; ++iy) {
        for (int ix = 0; ix < 2; ++ix) {
            const float rx0 = signs[ix] * inv_zoom * tan_x;
            const float ry0 = signs[iy] * inv_zoom * tan_y;
            const float rx = cr * rx0 - sr * ry0;
            const float ry = sr * rx0 + cr * ry0;
            const float rz = 1.0f;
            const float rpx = rx;
            const float rpy = cp * ry - sp * rz;
            const float rpz = sp * ry + cp * rz;
            const float dx = cy * rpx + sy * rpz;
            const float dy = rpy;
            const float dz = -sy * rpx + cy * rpz;
            if (dz <= 1e-4f) return false;
            const float ox = fabsf(dx / dz);
            const float oy = fabsf(dy / dz);
            // Tiny 0.15% safety pad prevents half-texel bilinear bleed at the edge.
            if (ox > tan_x * 0.9985f || oy > tan_y * 0.9985f) return false;
        }
    }
    return true;
}

static float reflex_compute_required_overscan_roll(
    float delta_yaw_rad,
    float delta_pitch_rad,
    float delta_roll_rad,
    float fov_y_rad,
    float aspect,
    float max_zoom
) {
    if (!isfinite(delta_yaw_rad) || !isfinite(delta_pitch_rad) ||
        !isfinite(delta_roll_rad) ||
        !isfinite(fov_y_rad) || !(fov_y_rad > 0.0f) ||
        !isfinite(aspect) || !(aspect > 0.0f)) {
        return 1.0f;
    }
    if (fabsf(delta_yaw_rad) < 1e-5f && fabsf(delta_pitch_rad) < 1e-5f &&
        fabsf(delta_roll_rad) < 1e-5f) {
        return 1.0f;
    }
    if (!isfinite(max_zoom) || max_zoom <= 1.0f) max_zoom = 1.08f;
    if (max_zoom > 1.25f) max_zoom = 1.25f;

    const float tan_y = tanf(fov_y_rad * 0.5f);
    const float tan_x = tan_y * aspect;
    if (overscan_corners_inside(1.0f, delta_yaw_rad, delta_pitch_rad,
                                delta_roll_rad, tan_x, tan_y)) {
        return 1.0f;
    }
    float lo = 1.0f / max_zoom;
    float hi = 1.0f;
    if (!overscan_corners_inside(lo, delta_yaw_rad, delta_pitch_rad,
                                 delta_roll_rad, tan_x, tan_y)) {
        return max_zoom;
    }
    for (int iter = 0; iter < 14; ++iter) {
        float mid = 0.5f * (lo + hi);
        if (overscan_corners_inside(mid, delta_yaw_rad, delta_pitch_rad,
                                    delta_roll_rad, tan_x, tan_y)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    float zoom = 1.0f / lo;
    if (zoom < 1.0f) zoom = 1.0f;
    if (zoom > max_zoom) zoom = max_zoom;
    return zoom;
}

float metal_reflex_compute_required_overscan(
    float delta_yaw_rad,
    float delta_pitch_rad,
    float fov_y_rad,
    float aspect,
    float max_zoom
) {
    return reflex_compute_required_overscan_roll(
        delta_yaw_rad, delta_pitch_rad, 0.0f, fov_y_rad, aspect, max_zoom);
}

void metal_reflex_record_relative_delta(
    MetalReflexContext *ctx,
    double dx,
    double dy,
    double now_s
) {
    if (!ctx || !isfinite(dx) || !isfinite(dy)) return;
    pthread_mutex_lock(&ctx->lock);
    ctx->rel_accum_x += dx;
    ctx->rel_accum_y += dy;
    if (isfinite(now_s) && (dx != 0.0 || dy != 0.0)) {
        ctx->rel_last_move_s = now_s;
    }
    if (isfinite(now_s)) {
        double ts = now_s;
        if (ctx->rel_ring_count > 0u) {
            uint32_t last_idx =
                (ctx->rel_ring_head + REFLEX_INPUT_RING - 1u) % REFLEX_INPUT_RING;
            if (ts < ctx->rel_ring[last_idx].t) ts = ctx->rel_ring[last_idx].t;
        }
        ctx->rel_ring[ctx->rel_ring_head].t = ts;
        ctx->rel_ring[ctx->rel_ring_head].ax = ctx->rel_accum_x;
        ctx->rel_ring[ctx->rel_ring_head].ay = ctx->rel_accum_y;
        ctx->rel_ring_head = (ctx->rel_ring_head + 1u) % REFLEX_INPUT_RING;
        if (ctx->rel_ring_count < REFLEX_INPUT_RING) ctx->rel_ring_count += 1u;
    }
    pthread_mutex_unlock(&ctx->lock);
}

void metal_reflex_on_real_frame_observed(
    MetalReflexContext *ctx,
    float observed_yaw_rad,
    float observed_pitch_rad,
    double frame_dt_s
) {
    (void)frame_dt_s;
    if (!ctx || !isfinite(observed_yaw_rad) || !isfinite(observed_pitch_rad)) return;

    pthread_mutex_lock(&ctx->lock);
    const double cur_mx = ctx->rel_accum_x;
    const double cur_my = ctx->rel_accum_y;

    const uint32_t i_now = ctx->rel_hist_idx & 3u;
    const uint32_t i_m1  = (ctx->rel_hist_idx - 1u) & 3u;
    const uint32_t i_m2  = (ctx->rel_hist_idx - 2u) & 3u;
    const uint32_t i_m3  = (ctx->rel_hist_idx - 3u) & 3u;

    const double dmx1 = cur_mx - ctx->rel_hist_x[i_m1];
    const double dmx2 = ctx->rel_hist_x[i_m1] - ctx->rel_hist_x[i_m2];
    const double dmx3 = ctx->rel_hist_x[i_m2] - ctx->rel_hist_x[i_m3];
    const double dmy2 = ctx->rel_hist_y[i_m1] - ctx->rel_hist_y[i_m2];
    const double dmy3 = ctx->rel_hist_y[i_m2] - ctx->rel_hist_y[i_m3];

    ctx->rel_hist_x[i_now] = cur_mx;
    ctx->rel_hist_y[i_now] = cur_my;
    ctx->rel_hist_idx += 1u;

    // Delay-aligned (2-frame lag) steady-direction mouse gain calibration.
    // Locks after 16 coherent samples so sign/gain never oscillates.
    if (ctx->rel_hist_idx >= 4u && !ctx->mouse_calib_locked) {
        if (fabs(dmx2) > 8.0 && (dmx1 * dmx2 > 0.0) && (dmx2 * dmx3 > 0.0) &&
            fabs((double)observed_yaw_rad) > 0.004 && fabs((double)observed_yaw_rad) < 0.25) {
            const double rpx = (double)observed_yaw_rad / dmx2;
            if (fabs(rpx) > 0.00015 && fabs(rpx) < 0.006) {
                ctx->mouse_sign_votes_x += (rpx > 0.0) ? 1 : -1;
                const bool sign_ok = (ctx->mouse_calib_samples < 3u) ||
                    ((rpx > 0.0) == (ctx->mouse_sign_votes_x > 0));
                if (sign_ok) {
                    const double alpha = (ctx->mouse_calib_samples < 6u) ? 0.30 : 0.12;
                    ctx->mouse_rad_per_count_x = (ctx->mouse_calib_samples == 0u)
                        ? rpx
                        : (1.0 - alpha) * ctx->mouse_rad_per_count_x + alpha * rpx;
                    ctx->mouse_calib_samples += 1u;
                    if (ctx->mouse_calib_samples >= 16u) {
                        ctx->mouse_calib_locked = true;
                    }
                }
            }
        }
        if (fabs(dmy2) > 8.0 && (dmy2 * dmy3 > 0.0) &&
            fabs((double)observed_pitch_rad) > 0.004 && fabs((double)observed_pitch_rad) < 0.25) {
            const double rpy = (double)observed_pitch_rad / dmy2;
            if (fabs(rpy) > 0.00015 && fabs(rpy) < 0.006) {
                ctx->mouse_sign_votes_y += (rpy > 0.0) ? 1 : -1;
                if (ctx->mouse_rad_per_count_y == 0.0 ||
                    ((rpy > 0.0) == (ctx->mouse_sign_votes_y > 0))) {
                    ctx->mouse_rad_per_count_y = (ctx->mouse_rad_per_count_y == 0.0)
                        ? rpy
                        : 0.85 * ctx->mouse_rad_per_count_y + 0.15 * rpy;
                }
            }
        }
    }

    // Arm per-subframe drain budget for this newly observed real frame.
    // Ignore huge outliers (e.g. camera cuts > 0.35 rad/frame).
    if (fabsf(observed_yaw_rad) < 0.35f) {
        ctx->last_obs_yaw_rad = (double)observed_yaw_rad;
        ctx->obs_rem_yaw_rad = (double)observed_yaw_rad;
    } else {
        ctx->last_obs_yaw_rad = 0.0;
        ctx->obs_rem_yaw_rad = 0.0;
    }
    if (fabsf(observed_pitch_rad) < 0.35f) {
        ctx->last_obs_pitch_rad = (double)observed_pitch_rad;
        ctx->obs_rem_pitch_rad = (double)observed_pitch_rad;
    } else {
        ctx->last_obs_pitch_rad = 0.0;
        ctx->obs_rem_pitch_rad = 0.0;
    }
    pthread_mutex_unlock(&ctx->lock);
}

static double lead_axis_step(
    double lead,
    double impulse,
    double *obs_rem,
    double last_obs,
    double sub_div,
    double dt_s,
    double max_lead_state
) {
    // 1. Drain a fraction of the real frame's realized rotation matching this subframe.
    double drain = last_obs / sub_div;
    if (*obs_rem > 0.0) {
        if (drain > *obs_rem) drain = *obs_rem;
        if (drain < 0.0) drain = 0.0;
        *obs_rem -= drain;
    } else if (*obs_rem < 0.0) {
        if (drain < *obs_rem) drain = *obs_rem;
        if (drain > 0.0) drain = 0.0;
        *obs_rem -= drain;
    } else {
        drain = 0.0;
    }

    const double prev_lead = lead;
    if (fabs(impulse) < 1e-7) {
        // When input is idle, realized camera motion may only drain existing lead
        // toward zero — never create a phantom reverse warp from rest or flip sign.
        if (prev_lead > 0.0 && drain > 0.0) {
            lead = prev_lead - drain;
            if (lead < 0.0) lead = 0.0;
        } else if (prev_lead < 0.0 && drain < 0.0) {
            lead = prev_lead - drain;
            if (lead > 0.0) lead = 0.0;
        }
    } else {
        lead = prev_lead + impulse - drain;
    }

    // Gentle exponential leak guarantees gain mismatch never drifts or winds up.
    // Faster return to zero when input is idle; mild damping during active motion.
    const double tau_s = (fabs(impulse) < 1e-7) ? 0.09 : 0.25;
    if (dt_s > 0.0 && dt_s < 0.25) {
        lead *= exp(-dt_s / tau_s);
    }

    if (lead > max_lead_state) lead = max_lead_state;
    if (lead < -max_lead_state) lead = -max_lead_state;
    if (fabs(lead) < 1e-6) lead = 0.0;
    return lead;
}

bool metal_reflex_compute_lead_warp(
    MetalReflexContext *ctx,
    uint32_t sub_frames_per_real,
    double now_s,
    uint32_t width, uint32_t height,
    float fov_y_rad, float aspect,
    MetalReflexWarpParams *out_params
) {
    if (!ctx || !out_params) return false;
    if (width == 0 || height == 0) return false;
    if (!isfinite(fov_y_rad) || !(fov_y_rad > 0.0f)) return false;
    if (!isfinite(aspect) || !(aspect > 0.0f)) return false;
    if (!isfinite(now_s)) return false;
    if (sub_frames_per_real == 0) sub_frames_per_real = 1;
    if (sub_frames_per_real > 6) sub_frames_per_real = 6;

    memset(out_params, 0, sizeof(*out_params));
    out_params->width = width;
    out_params->height = height;
    out_params->fov_y_rad = fov_y_rad;
    out_params->aspect = aspect;

    // Soft-clamp limit: +/- 1.25 degrees (0.0218 rad) cuts onset latency immediately
    // while keeping required overscan tiny (<= 1.048x, ~2.3% per side) and eliminating
    // visible perspective distortion or edge artifacts during fast mouse flicks.
    const double max_warp = 0.0218;
    const double max_state = max_warp * 1.45;
    const double max_overscan_cap = 1.052;

    pthread_mutex_lock(&ctx->lock);
    double dt_s = 0.00833;
    if (ctx->last_lead_eval_s > 0.0 && now_s > ctx->last_lead_eval_s) {
        dt_s = now_s - ctx->last_lead_eval_s;
        if (dt_s > 0.1) dt_s = 0.1;
    }
    ctx->last_lead_eval_s = now_s;

    // Consume incremental live mouse delta and smooth velocity with a 12 ms EMA
    // to eliminate 125 Hz USB HID packet beat-frequency jitter against 120 Hz subframes,
    // snapping cleanly to zero once mouse movement has been idle for >20 ms.
    const double dm_x = ctx->rel_accum_x - ctx->rel_last_consumed_x;
    const double dm_y = ctx->rel_accum_y - ctx->rel_last_consumed_y;
    ctx->rel_last_consumed_x = ctx->rel_accum_x;
    ctx->rel_last_consumed_y = ctx->rel_accum_y;
    const double v_alpha = 1.0 - exp(-dt_s / 0.012);
    ctx->rel_vel_x += v_alpha * ((dm_x / dt_s) - ctx->rel_vel_x);
    ctx->rel_vel_y += v_alpha * ((dm_y / dt_s) - ctx->rel_vel_y);
    if (fabs(dm_x) < 1e-6 && (now_s - ctx->rel_last_move_s) > 0.020) ctx->rel_vel_x = 0.0;
    if (fabs(dm_y) < 1e-6 && (now_s - ctx->rel_last_move_s) > 0.020) ctx->rel_vel_y = 0.0;
    if (fabs(ctx->rel_vel_x) < 2.0 && fabs(dm_x) < 1e-6) ctx->rel_vel_x = 0.0;
    if (fabs(ctx->rel_vel_y) < 2.0 && fabs(dm_y) < 1e-6) ctx->rel_vel_y = 0.0;

    double imp_yaw = 0.0;
    double imp_pitch = 0.0;
    if (ctx->mouse_calib_samples >= 4u) {
        const double conf_m = (ctx->mouse_calib_samples >= 8u)
            ? 1.0
            : ((double)ctx->mouse_calib_samples / 8.0);
        imp_yaw += (ctx->rel_vel_x * dt_s) * ctx->mouse_rad_per_count_x * conf_m;
        imp_pitch += (ctx->rel_vel_y * dt_s) * ctx->mouse_rad_per_count_y * conf_m;
    }

    // Also include live gamepad stick velocity if calibrated and active.
    if (ctx->camera_gain_confidence > 0.05 && ctx->input_ring_count > 0u) {
        const uint32_t last_idx =
            (ctx->input_ring_head + REFLEX_INPUT_RING - 1u) % REFLEX_INPUT_RING;
        const float sx = ctx->input_ring[last_idx].x;
        const float sy = ctx->input_ring[last_idx].y;
        const float shaped_x = reflex_shape_stick(sx, ctx->stick_deadzone, ctx->stick_gamma);
        const float shaped_y = reflex_shape_stick(sy, ctx->stick_deadzone, ctx->stick_gamma);
        if (fabsf(sx) > REFLEX_GAIN_DEADZONE && ctx->camera_gain_samples_yaw > 0u) {
            imp_yaw += ctx->learned_gain_yaw * (double)shaped_x * dt_s * ctx->camera_gain_confidence;
        }
        if (fabsf(sy) > REFLEX_GAIN_DEADZONE && ctx->camera_gain_samples_pitch > 0u) {
            imp_pitch += ctx->learned_gain_pitch * (double)shaped_y * dt_s * ctx->camera_gain_confidence;
        }
    }

    const double sub_div = (double)sub_frames_per_real;
    ctx->lead_yaw_rad = lead_axis_step(
        ctx->lead_yaw_rad, imp_yaw, &ctx->obs_rem_yaw_rad,
        ctx->last_obs_yaw_rad, sub_div, dt_s, max_state);
    ctx->lead_pitch_rad = lead_axis_step(
        ctx->lead_pitch_rad, imp_pitch, &ctx->obs_rem_pitch_rad,
        ctx->last_obs_pitch_rad, sub_div, dt_s, max_state);

    const double target_yaw = max_warp * tanh(ctx->lead_yaw_rad / max_warp);
    const double target_pitch = max_warp * tanh(ctx->lead_pitch_rad / max_warp);

    // Light 4 ms output polish paired with the 12 ms velocity EMA keeps onset <= 16.7 ms
    // while suppressing 125 Hz USB mouse beat-frequency jitter cleanly.
    const double w_alpha = 1.0 - exp(-dt_s / 0.004);
    ctx->smooth_warp_yaw_rad += w_alpha * (target_yaw - ctx->smooth_warp_yaw_rad);
    ctx->smooth_warp_pitch_rad += w_alpha * (target_pitch - ctx->smooth_warp_pitch_rad);
    if (fabs(ctx->smooth_warp_yaw_rad) < 1e-5 && fabs(target_yaw) < 1e-5) ctx->smooth_warp_yaw_rad = 0.0;
    if (fabs(ctx->smooth_warp_pitch_rad) < 1e-5 && fabs(target_pitch) < 1e-5) ctx->smooth_warp_pitch_rad = 0.0;

    const float yaw_out = (float)ctx->smooth_warp_yaw_rad;
    const float pitch_out = (float)ctx->smooth_warp_pitch_rad;

    // v1.0 idle overscan release: after the filtered warp has stayed near zero
    // for >= 0.25 s, smoothly slew the overscan envelope back to 1.0000x so a
    // stationary camera pays zero zoom and zero warp overhead.
    const bool warp_near_rest =
        fabsf(yaw_out) < 0.00015f && fabsf(pitch_out) < 0.00015f;
    bool idle_release = false;
    if (warp_near_rest) {
        if (!ctx->warp_idle_tracking) {
            ctx->warp_idle_tracking = true;
            ctx->warp_idle_since_s = now_s;
        } else if (now_s - ctx->warp_idle_since_s >= 0.25) {
            idle_release = true;
        }
    } else {
        ctx->warp_idle_tracking = false;
    }

    // Steady zero-punch overscan envelope:
    // NEVER jump zoom in 1 frame (an instantaneous 1.00->1.09x zoom shifts border
    // objects by 80+ px in 8 ms and looks like a camera quake!). Instead, once
    // calibration is active, hold a steady imperceptible overscan margin matching
    // max_warp (~1.048x) with ultra-gentle slew (0.04/s); mirrored-blur fallback
    // seamlessly covers any transient while slewing in. At rest >= 0.25 s the
    // envelope releases smoothly at 0.25/s (1.046x -> 1.0000x in ~0.18 s) back
    // to exact 1.0000x so a stationary camera pays zero zoom overhead.
    const bool warp_armed = (ctx->mouse_calib_samples >= 4u || ctx->camera_gain_confidence > 0.05);
    const float steady_zoom = warp_armed
        ? metal_reflex_compute_required_overscan((float)max_warp, 0.0f, fov_y_rad, aspect, (float)max_overscan_cap)
        : 1.0f;
    const float target_zoom = idle_release ? 1.0f : steady_zoom;
    if (ctx->smooth_overscan_zoom < 1.0) ctx->smooth_overscan_zoom = 1.0;
    if ((double)target_zoom > ctx->smooth_overscan_zoom) {
        ctx->smooth_overscan_zoom += 0.04 * dt_s;
        if (ctx->smooth_overscan_zoom > (double)target_zoom) {
            ctx->smooth_overscan_zoom = (double)target_zoom;
        }
    } else if ((double)target_zoom < ctx->smooth_overscan_zoom) {
        ctx->smooth_overscan_zoom -= 0.25 * dt_s;
        if (ctx->smooth_overscan_zoom < (double)target_zoom) {
            ctx->smooth_overscan_zoom = (double)target_zoom;
        }
    }

    out_params->delta_yaw_rad = yaw_out;
    out_params->delta_pitch_rad = pitch_out;
    out_params->overscan_zoom = (float)ctx->smooth_overscan_zoom;
    out_params->auto_overscan = false;
    out_params->max_overscan_zoom = (float)max_overscan_cap;
    pthread_mutex_unlock(&ctx->lock);
    metal_reflex_apply_action_warp(ctx, now_s, out_params);
    return true;
}

// ---------------------------------------------------------------------------
// v0.8: Zero-latency coupled extrapolation residual warp.
// ---------------------------------------------------------------------------
bool metal_reflex_compute_extrap_residual_warp(
    MetalReflexContext *ctx,
    const MetalReflexExtrapWarpInput *input,
    MetalReflexWarpParams *out_params
) {
    if (!input || !out_params) return false;
    if (input->width == 0 || input->height == 0) return false;
    if (!isfinite(input->fov_y_rad) || !(input->fov_y_rad > 0.0f)) return false;
    if (!isfinite(input->aspect) || !(input->aspect > 0.0f)) return false;
    if (!isfinite(input->alpha)) return false;
    if (!isfinite(input->extrap_obs_yaw_rad) ||
        !isfinite(input->extrap_obs_pitch_rad)) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        if (!isfinite(input->delta_pos[i]) ||
            !isfinite(input->extrap_obs_pos[i])) {
            return false;
        }
    }
    if (input->has_depth) {
        if (!isfinite(input->near_plane) || !isfinite(input->far_plane) ||
            !(input->near_plane > 0.0f) ||
            !(input->far_plane > input->near_plane)) {
            return false;
        }
    }

    double live_yaw = 0.0;
    double live_pitch = 0.0;
    if (input->use_context_input) {
        if (!ctx) return false;
        if (!isfinite(input->frame_render_time_s) ||
            !isfinite(input->present_time_s)) {
            return false;
        }
        pthread_mutex_lock(&ctx->lock);
        double confidence = ctx->camera_gain_confidence;
        if (!isfinite(confidence) || confidence < 0.0) confidence = 0.0;
        if (confidence > 1.0) confidence = 1.0;
        const double gain_yaw =
            (ctx->camera_gain_samples_yaw > 0u) ? ctx->learned_gain_yaw : 0.0;
        const double gain_pitch =
            (ctx->camera_gain_samples_pitch > 0u) ? ctx->learned_gain_pitch : 0.0;
        if (gain_yaw != 0.0 && confidence > 0.0) {
            live_yaw += gain_yaw *
                integrate_input_locked(ctx, input->frame_render_time_s,
                                       input->present_time_s, true) * confidence;
        }
        if (gain_pitch != 0.0 && confidence > 0.0) {
            live_pitch += gain_pitch *
                integrate_input_locked(ctx, input->frame_render_time_s,
                                       input->present_time_s, false) * confidence;
        }
        if (ctx->mouse_calib_samples >= 4u &&
            input->present_time_s >= input->frame_render_time_s) {
            const double conf_m = (ctx->mouse_calib_samples >= 8u)
                ? 1.0 : ((double)ctx->mouse_calib_samples / 8.0);
            const double dm_x = rel_accum_at_locked(
                ctx, input->present_time_s, true) -
                rel_accum_at_locked(ctx, input->frame_render_time_s, true);
            const double dm_y = rel_accum_at_locked(
                ctx, input->present_time_s, false) -
                rel_accum_at_locked(ctx, input->frame_render_time_s, false);
            live_yaw += dm_x * ctx->mouse_rad_per_count_x * conf_m;
            live_pitch += dm_y * ctx->mouse_rad_per_count_y * conf_m;
        }
        pthread_mutex_unlock(&ctx->lock);
    } else {
        if (!isfinite(input->delta_yaw_rad) ||
            !isfinite(input->delta_pitch_rad)) {
            return false;
        }
        live_yaw = (double)input->delta_yaw_rad;
        live_pitch = (double)input->delta_pitch_rad;
    }

    // Exact residual between the live camera pose since real frame N and the
    // zero-holdback extrapolation prediction alpha * previous_observed_delta.
    const double alpha = (double)input->alpha;
    const double res_yaw = live_yaw - alpha * (double)input->extrap_obs_yaw_rad;
    const double res_pitch = live_pitch - alpha * (double)input->extrap_obs_pitch_rad;

    // Smooth +/- 2.0 degree saturation keeps extreme stops/flicks bounded while
    // remaining effectively linear for sub-degree steady-state residuals.
    const double max_res = 2.0 * M_PI / 180.0;
    const double corr_yaw = max_res * tanh(res_yaw / max_res);
    const double corr_pitch = max_res * tanh(res_pitch / max_res);

    memset(out_params, 0, sizeof(*out_params));
    out_params->width = input->width;
    out_params->height = input->height;
    out_params->fov_y_rad = input->fov_y_rad;
    out_params->aspect = input->aspect;
    out_params->delta_yaw_rad = (float)corr_yaw;
    out_params->delta_pitch_rad = (float)corr_pitch;
    for (int i = 0; i < 3; ++i) {
        out_params->delta_pos[i] =
            (float)((double)input->delta_pos[i] -
                    alpha * (double)input->extrap_obs_pos[i]);
    }
    out_params->depth_reversed_z =
        input->has_depth ? input->depth_reversed_z : false;
    out_params->near_plane = input->has_depth ? input->near_plane : 0.0f;
    out_params->far_plane = input->has_depth ? input->far_plane : 0.0f;
    out_params->foreground_lock_depth_m =
        (input->has_depth && isfinite(input->foreground_lock_depth_m) &&
         input->foreground_lock_depth_m > 0.0f)
            ? input->foreground_lock_depth_m : 0.0f;
    float cap = (isfinite(input->max_overscan_zoom) &&
                 input->max_overscan_zoom > 1.0f)
        ? input->max_overscan_zoom : 1.25f;
    if (cap > 1.25f) cap = 1.25f;
    const float req_zoom = metal_reflex_compute_required_overscan(
        (float)corr_yaw, (float)corr_pitch, input->fov_y_rad,
        input->aspect, cap);
    out_params->overscan_zoom = req_zoom;
    out_params->auto_overscan = false;
    out_params->max_overscan_zoom = cap;
    double action_now = input->present_time_s;
    if (!isfinite(action_now) || action_now == 0.0) {
        if (isfinite(input->frame_render_time_s) && input->frame_render_time_s != 0.0) {
            action_now = input->frame_render_time_s;
        } else {
            pthread_mutex_lock(&ctx->lock);
            action_now = ctx->action_has_record_s ? ctx->action_last_record_s : 0.0;
            pthread_mutex_unlock(&ctx->lock);
        }
    }
    metal_reflex_apply_action_warp(ctx, action_now, out_params);
    return true;
}

float metal_reflex_get_suggested_fg_lock_depth(
    MetalReflexContext *ctx,
    float near_plane,
    float far_plane,
    bool depth_reversed_z
) {
    if (!ctx) return 0.0f;
    if (!isfinite(near_plane) || !isfinite(far_plane) ||
        !(near_plane > 0.0f) || !(far_plane > near_plane)) {
        return 0.0f;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->fg_decode_near = near_plane;
    ctx->fg_decode_far = far_plane;
    ctx->fg_decode_reversed = depth_reversed_z;
    ctx->fg_decode_planes_valid = true;
    const float raw = (ctx->suggested_fg_lock_ndc_smooth > 0.0f)
        ? ctx->suggested_fg_lock_ndc_smooth
        : ctx->suggested_fg_lock_ndc_raw;
    if (!(isfinite(raw) && raw > 0.0f)) {
        ctx->suggested_fg_lock_ndc_smooth = 0.0f;
        ctx->suggested_fg_lock_ndc = 0.0f;
        ctx->suggested_fg_lock_depth_m = 0.0f;
        pthread_mutex_unlock(&ctx->lock);
        return 0.0f;
    }
    float z = reflex_decode_depth_ndc_host(
        raw, near_plane, far_plane, depth_reversed_z);
    if (!isfinite(z) || !(z > 0.0f)) {
        ctx->suggested_fg_lock_ndc = 0.0f;
        ctx->suggested_fg_lock_depth_m = 0.0f;
        pthread_mutex_unlock(&ctx->lock);
        return 0.0f;
    }
    float cut = z;
    if (cut < 1.5f) cut = 1.5f;
    if (cut > 8.0f) cut = 8.0f;
    ctx->suggested_fg_lock_depth_m = cut;
    ctx->suggested_fg_lock_ndc = reflex_encode_depth_ndc_host(
        cut, near_plane, far_plane, depth_reversed_z);
    pthread_mutex_unlock(&ctx->lock);
    return cut;
}

// ---------------------------------------------------------------------------
// v1.4: Anticipatory action-warp (steering lean + trigger kick + reticle).
// All state is zero-initialised / zero-safe: a context with every action flag
// disabled keeps apply_action_warp a bit-exact no-op.
// ---------------------------------------------------------------------------
static void reflex_action_clear_locked(MetalReflexContext *ctx) {
    ctx->action_rt_armed = true;
    ctx->action_has_record_s = false;
    ctx->action_has_eval_s = false;
    ctx->action_has_kick_s = false;
    ctx->action_last_record_s = 0.0;
    ctx->action_last_eval_s = 0.0;
    ctx->action_last_kick_s = 0.0;
    ctx->action_ls_x_ema = 0.0f;
    ctx->action_left_trigger = 0.0f;
    ctx->action_right_trigger = 0.0f;
    ctx->action_yaw_rad = 0.0f;
    ctx->action_pitch_rad = 0.0f;
    ctx->action_roll_rad = 0.0f;
    ctx->action_fov_punch = 0.0f;
    ctx->action_reticle_pulse = 0.0f;
}

static void reflex_action_reset_at_locked(MetalReflexContext *ctx, double now_s) {
    reflex_action_clear_locked(ctx);
    ctx->action_has_record_s = true;
    ctx->action_last_record_s = now_s;
    ctx->action_has_eval_s = true;
    ctx->action_last_eval_s = now_s;
}

static void reflex_action_decay_locked(MetalReflexContext *ctx, double now_s) {
    if (!ctx->action_has_eval_s) {
        ctx->action_has_eval_s = true;
        ctx->action_last_eval_s = now_s;
        return;
    }
    if (now_s < ctx->action_last_eval_s) {
        reflex_action_reset_at_locked(ctx, now_s);
        return;
    }
    const double dt = now_s - ctx->action_last_eval_s;
    ctx->action_last_eval_s = now_s;
    if (dt <= 0.0) return;
    double tau_ms = (double)ctx->action_cfg.decay_tau_ms;
    if (!(tau_ms > 0.0)) tau_ms = REFLEX_ACTION_DEFAULT_DECAY_TAU_MS;
    const double x = dt * 1000.0 / tau_ms;
    const float f = (x > 80.0) ? 0.0f : (float)exp(-x);
    ctx->action_yaw_rad *= f;
    ctx->action_pitch_rad *= f;
    ctx->action_roll_rad *= f;
    ctx->action_fov_punch *= f;
    ctx->action_reticle_pulse *= f;
    if (fabsf(ctx->action_yaw_rad) < 1e-7f) ctx->action_yaw_rad = 0.0f;
    if (fabsf(ctx->action_pitch_rad) < 1e-7f) ctx->action_pitch_rad = 0.0f;
    if (fabsf(ctx->action_roll_rad) < 1e-7f) ctx->action_roll_rad = 0.0f;
    if (fabsf(ctx->action_fov_punch) < 1e-9f) ctx->action_fov_punch = 0.0f;
    if (fabsf(ctx->action_reticle_pulse) < 1e-7f) ctx->action_reticle_pulse = 0.0f;
}

void metal_reflex_set_action_config(MetalReflexContext *ctx, const MetalReflexActionConfig *cfg) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->lock);
    if (cfg) {
        ctx->action_cfg = reflex_sanitize_action_config(*cfg);
    } else {
        ctx->action_cfg = reflex_default_action_config();
    }
    reflex_action_clear_locked(ctx);
    pthread_mutex_unlock(&ctx->lock);
}

void metal_reflex_record_action(
    MetalReflexContext *ctx,
    float left_stick_x,
    float left_stick_y,
    float left_trigger,
    float right_trigger,
    uint32_t buttons_mask,
    double now_s
) {
    (void)left_stick_y;
    if (!ctx || !isfinite(now_s)) return;
    if (!isfinite(left_stick_x)) left_stick_x = 0.0f;
    if (!isfinite(left_trigger)) left_trigger = 0.0f;
    if (!isfinite(right_trigger)) right_trigger = 0.0f;
    left_stick_x = fminf(fmaxf(left_stick_x, -1.0f), 1.0f);
    left_trigger = fminf(fmaxf(left_trigger, 0.0f), 1.0f);
    right_trigger = fminf(fmaxf(right_trigger, 0.0f), 1.0f);

    pthread_mutex_lock(&ctx->lock);
    const MetalReflexActionConfig cfg = ctx->action_cfg;
    const bool backward =
        (ctx->action_has_record_s && now_s < ctx->action_last_record_s - 1e-9) ||
        (ctx->action_has_eval_s && now_s < ctx->action_last_eval_s - 1e-9);
    if (backward) {
        reflex_action_reset_at_locked(ctx, now_s);
    } else {
        reflex_action_decay_locked(ctx, now_s);
    }

    double rec_dt = 0.0;
    if (!backward && ctx->action_has_record_s && now_s > ctx->action_last_record_s) {
        rec_dt = now_s - ctx->action_last_record_s;
        if (rec_dt > 1.0) rec_dt = 1.0;
    }
    const float alpha = (rec_dt > 0.0)
        ? (float)(1.0 - exp(-rec_dt / 0.025)) : 0.0f;
    const float delta_ls = left_stick_x - ctx->action_ls_x_ema;
    ctx->action_ls_x_ema += alpha * (left_stick_x - ctx->action_ls_x_ema);
    ctx->action_last_record_s = now_s;
    ctx->action_has_record_s = true;
    ctx->action_left_trigger = left_trigger;
    ctx->action_right_trigger = right_trigger;
    ctx->action_buttons_mask = buttons_mask;

    if (cfg.enable_steering_lean) {
        const float sat = tanhf(delta_ls * 2.5f);
        const float max_yaw = cfg.max_steer_yaw_deg * (float)M_PI / 180.0f;
        const float max_roll = cfg.max_steer_roll_deg * (float)M_PI / 180.0f;
        ctx->action_yaw_rad = max_yaw * sat;
        ctx->action_roll_rad = max_roll * sat;
    } else {
        ctx->action_yaw_rad = 0.0f;
        ctx->action_roll_rad = 0.0f;
    }

    const float thr = cfg.trigger_threshold;
    if (right_trigger < thr * 0.75f) {
        ctx->action_rt_armed = true;
    }
    if (cfg.enable_trigger_kick) {
        if (ctx->action_rt_armed && right_trigger >= thr) {
            ctx->action_rt_armed = false;
            const bool cooldown_ok = !ctx->action_has_kick_s ||
                (now_s - ctx->action_last_kick_s >=
                 (double)cfg.trigger_cooldown_ms * 1e-3);
            if (cooldown_ok) {
                if (left_trigger >= cfg.aim_threshold) {
                    ctx->action_pitch_rad =
                        cfg.trigger_kick_pitch_deg * (float)M_PI / 180.0f;
                    ctx->action_fov_punch = cfg.trigger_fov_punch;
                    ctx->action_reticle_pulse = 1.0f;
                } else {
                    // Hip-fire: gentler 45% FOV punch only.
                    ctx->action_pitch_rad = 0.0f;
                    ctx->action_fov_punch = 0.45f * cfg.trigger_fov_punch;
                    ctx->action_reticle_pulse = 0.7f;
                }
                ctx->action_last_kick_s = now_s;
                ctx->action_has_kick_s = true;
                ctx->action_kicks_triggered += 1u;
            }
        }
    } else {
        if (right_trigger >= thr) ctx->action_rt_armed = false;
        ctx->action_pitch_rad = 0.0f;
        ctx->action_fov_punch = 0.0f;
        ctx->action_reticle_pulse = 0.0f;
    }
    pthread_mutex_unlock(&ctx->lock);
}

void metal_reflex_apply_action_warp(
    MetalReflexContext *ctx,
    double now_s,
    MetalReflexWarpParams *inout_params
) {
    if (!ctx || !inout_params || !isfinite(now_s)) return;

    pthread_mutex_lock(&ctx->lock);
    const MetalReflexActionConfig cfg = ctx->action_cfg;
    const bool any_enabled = cfg.enable_steering_lean ||
                             cfg.enable_trigger_kick ||
                             cfg.enable_reticle_overlay;
    if (!any_enabled) {
        pthread_mutex_unlock(&ctx->lock);
        return;
    }
    if (ctx->action_has_eval_s && now_s < ctx->action_last_eval_s) {
        reflex_action_reset_at_locked(ctx, now_s);
    } else {
        reflex_action_decay_locked(ctx, now_s);
    }
    const float yaw = ctx->action_yaw_rad;
    const float pitch = ctx->action_pitch_rad;
    const float roll = ctx->action_roll_rad;
    const float fov_punch = ctx->action_fov_punch;
    const float reticle_pulse = ctx->action_reticle_pulse;
    const bool aiming = ctx->action_left_trigger >= cfg.aim_threshold;
    pthread_mutex_unlock(&ctx->lock);

    if (cfg.enable_steering_lean) {
        if (yaw != 0.0f) inout_params->delta_yaw_rad += yaw;
        if (roll != 0.0f) inout_params->delta_roll_rad += roll;
    }
    if (cfg.enable_trigger_kick) {
        if (pitch != 0.0f) inout_params->delta_pitch_rad += pitch;
        if (fov_punch != 0.0f) {
            float base = inout_params->overscan_zoom;
            if (!(isfinite(base) && base > 1.0f)) base = 1.0f;
            inout_params->overscan_zoom = base * (1.0f + fov_punch);
        }
    }
    if (cfg.enable_reticle_overlay) {
        if (aiming) {
            inout_params->enable_reticle_overlay = true;
            inout_params->reticle_pulse = reticle_pulse;
        } else {
            inout_params->enable_reticle_overlay = false;
        }
    }
}

void metal_reflex_reset_latency_stats(MetalReflexContext *ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->lock);
    ctx->latency_window_count = 0;
    ctx->latency_window_pos = 0;
    ctx->p50_latency_ms = 0.0;
    ctx->p95_latency_ms = 0.0;
    ctx->p99_latency_ms = 0.0;
    ctx->min_latency_ms = 0.0;
    pthread_mutex_unlock(&ctx->lock);
}

void metal_reflex_get_stats(const MetalReflexContext *ctx, MetalReflexStats *out_stats) {
    if (!ctx || !out_stats) return;
    MetalReflexContext *mctx = (MetalReflexContext *)ctx;
    pthread_mutex_lock(&mctx->lock);
    out_stats->ema_cpu_sim_ms = mctx->ema_cpu_sim_ms;
    out_stats->ema_gpu_ms = mctx->ema_gpu_ms;
    out_stats->last_sleep_ms = mctx->last_sleep_ms;
    out_stats->last_input_to_gpu_done_ms = mctx->last_input_to_gpu_done_ms;
    out_stats->frames_paced = mctx->frames_paced;
    out_stats->frames_warped = mctx->frames_warped;
    out_stats->p90_cpu_sim_ms = mctx->p90_cpu_sim_ms;
    out_stats->p90_gpu_ms = mctx->p90_gpu_ms;
    out_stats->last_input_to_submit_ms = mctx->last_input_to_submit_ms;
    out_stats->last_submit_to_gpu_done_ms = mctx->last_submit_to_gpu_done_ms;
    out_stats->p50_latency_ms = mctx->p50_latency_ms;
    out_stats->p95_latency_ms = mctx->p95_latency_ms;
    out_stats->p99_latency_ms = mctx->p99_latency_ms;
    out_stats->min_latency_ms = mctx->min_latency_ms;
    out_stats->learned_gain_yaw = (float)mctx->learned_gain_yaw;
    out_stats->learned_gain_pitch = (float)mctx->learned_gain_pitch;
    out_stats->camera_gain_confidence = (float)mctx->camera_gain_confidence;
    out_stats->mouse_rad_per_count_x = (float)mctx->mouse_rad_per_count_x;
    out_stats->mouse_rad_per_count_y = (float)mctx->mouse_rad_per_count_y;
    out_stats->mouse_calib_samples = mctx->mouse_calib_samples;
    out_stats->mouse_calib_locked = mctx->mouse_calib_locked;
    out_stats->current_overscan_zoom =
        mctx->smooth_overscan_zoom >= 1.0 ? (float)mctx->smooth_overscan_zoom : 1.0f;
    out_stats->suggested_fg_lock_ndc = mctx->suggested_fg_lock_ndc;
    out_stats->suggested_fg_lock_depth_m = mctx->suggested_fg_lock_depth_m;
    out_stats->learned_stick_gamma = mctx->stick_gamma;
    out_stats->learned_stick_deadzone = mctx->stick_deadzone;
    out_stats->ema_input_read_offset_ms = mctx->ema_input_read_offset_ms;
    out_stats->action_kicks_triggered = mctx->action_kicks_triggered;
    pthread_mutex_unlock(&mctx->lock);
}
