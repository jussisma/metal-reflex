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
    uint32_t pad0;
    uint32_t pad1;
} ReflexWarpUniforms;

_Static_assert(sizeof(ReflexWarpUniforms) == 64, "shader uniform layout must stay 64 bytes");

#define REFLEX_WINDOW METAL_REFLEX_ROLLING_WINDOW
#define REFLEX_LATENCY_WINDOW METAL_REFLEX_LATENCY_WINDOW

struct MetalReflexContext {
    id<MTLDevice> device;
    id<MTLSharedEvent> gpu_event;
    id<MTLComputePipelineState> pso_warp;
    id<MTLTexture> dummy_depth;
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
};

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

MetalReflexContext *metal_reflex_create(void *mtl_device, const MetalReflexConfig *config) {
    if (!mtl_device || !config) return NULL;
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
        id<MTLSharedEvent> ev = [device newSharedEvent];
        if (!ev) return NULL;

        id<MTLComputePipelineState> pso = nil;
        id<MTLTexture> dummy_depth = nil;
        id<MTLTexture> dummy_ui = nil;
        if (config->enable_frame_warp) {
            NSError *err = nil;
            NSString *src = load_warp_shader();
            if (!src) {
                fprintf(stderr, "[metal-reflex] missing embedded shader and shaders/reflex_warp.metal\n");
                return NULL;
            }
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion3_2;
            id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                fprintf(stderr, "[metal-reflex] MSL compile failed: %s\n", err.localizedDescription.UTF8String);
                return NULL;
            }
            id<MTLFunction> fn = [lib newFunctionWithName:@"reflex_frame_warp"];
            pso = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) {
                fprintf(stderr, "[metal-reflex] pipeline error: %s\n", err.localizedDescription.UTF8String);
                return NULL;
            }
            dummy_depth = make_dummy_texture(device, MTLPixelFormatR32Float);
            dummy_ui = make_dummy_texture(device, MTLPixelFormatRGBA8Unorm);
            if (!dummy_depth || !dummy_ui) {
                fprintf(stderr, "[metal-reflex] failed to allocate dummy textures\n");
                return NULL;
            }
        }

        MetalReflexContext *ctx = (MetalReflexContext *)calloc(1, sizeof(MetalReflexContext));
        ctx->device = device;
        ctx->gpu_event = ev;
        ctx->pso_warp = pso;
        ctx->dummy_depth = dummy_depth;
        ctx->dummy_ui = dummy_ui;
        ctx->config = *config;
        if (ctx->config.max_frames_in_flight == 0) ctx->config.max_frames_in_flight = 1;
        if (ctx->config.ema_alpha <= 0.0 || ctx->config.ema_alpha > 1.0) ctx->config.ema_alpha = 0.25;
        if (ctx->config.safety_margin_ms <= 0.0) ctx->config.safety_margin_ms = 0.75;
        if (!isfinite(ctx->config.target_fps) || ctx->config.target_fps < 0.0) {
            ctx->config.target_fps = 0.0;
        }
        ctx->mode = METAL_REFLEX_MODE_ON;
        pthread_mutex_init(&ctx->lock, NULL);
        return ctx;
    }
}

void metal_reflex_destroy(MetalReflexContext *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->pso_warp = nil;
        ctx->dummy_depth = nil;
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

    pthread_mutex_lock(&ctx->lock);
    if (ctx->mode == METAL_REFLEX_MODE_OFF) {
        ctx->last_sleep_ms = 0.0;
        pthread_mutex_unlock(&ctx->lock);
        return;
    }
    if (ctx->next_signal >= ctx->config.max_frames_in_flight) {
        wait_val = ctx->next_signal - ctx->config.max_frames_in_flight + 1;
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
    }
    if (ctx->config.target_fps > 0.0) {
        period_ms = 1000.0 / ctx->config.target_fps;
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

bool metal_reflex_encode_frame_warp_ex(
    MetalReflexContext *ctx,
    void *mtl_command_buffer,
    void *color_in,
    void *depth_in,
    void *ui_tex,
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
        bool use_ui = (ui_tex != NULL);
        id<MTLTexture> ui_texture = use_ui
            ? (__bridge id<MTLTexture>)ui_tex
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

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_warp];
        [enc setTexture:color_in_tex atIndex:0];
        [enc setTexture:color_out_tex atIndex:1];
        [enc setTexture:depth_tex atIndex:2];
        [enc setTexture:ui_texture atIndex:3];
        [enc setBytes:&u length:sizeof(u) atIndex:0];
        [enc dispatchThreads:MTLSizeMake(params->width, params->height, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];

        pthread_mutex_lock(&ctx->lock);
        ctx->frames_warped += 1;
        pthread_mutex_unlock(&ctx->lock);
        return true;
    }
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
        mode != METAL_REFLEX_MODE_ON_PLUS_BOOST) {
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
    pthread_mutex_unlock(&mctx->lock);
}
