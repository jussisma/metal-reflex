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

struct MetalReflexContext {
    id<MTLDevice> device;
    id<MTLSharedEvent> gpu_event;
    id<MTLComputePipelineState> pso_warp;
    id<MTLTexture> dummy_depth;
    id<MTLTexture> dummy_ui;
    MetalReflexConfig config;
    pthread_mutex_t lock;

    uint64_t next_signal;
    uint64_t last_sim_start_ns;
    uint64_t pending_sim_start_ns;
    uint64_t last_submit_ns;
    uint64_t last_frame_start_ns;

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

static double compute_p90(const double *window, uint32_t count) {
    if (count == 0) return 0.0;
    if (count > REFLEX_WINDOW) count = REFLEX_WINDOW;
    double sorted[REFLEX_WINDOW];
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
    uint32_t rank = (uint32_t)ceil(0.9 * (double)count);
    if (rank == 0) rank = 1;
    if (rank > count) rank = count;
    return sorted[rank - 1];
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

    pthread_mutex_lock(&ctx->lock);
    if (ctx->next_signal >= ctx->config.max_frames_in_flight) {
        wait_val = ctx->next_signal - ctx->config.max_frames_in_flight + 1;
    }
    // Conservative percentile estimate alongside EMA so transient CPU/GPU spikes
    // don't cause under-sleep and micro-stutter.
    gpu_ms = fmax(ctx->ema_gpu_ms, ctx->p90_gpu_ms);
    cpu_ms = fmax(ctx->ema_cpu_sim_ms, ctx->p90_cpu_sim_ms);
    last_sub = ctx->last_submit_ns;
    last_frame = ctx->last_frame_start_ns;
    margin = ctx->config.safety_margin_ms;
    if (ctx->config.target_fps > 0.0) {
        period_ms = 1000.0 / ctx->config.target_fps;
    }
    pthread_mutex_unlock(&ctx->lock);

    // Step 1: Hard cap in-flight frames via MTLSharedEvent
    if (wait_val > 0) {
        while (ctx->gpu_event.signaledValue < wait_val) {
            sleep_ms_precise(0.15);
        }
    }

    // Step 2: Adaptive late-latch sleep so CPU starts just in time before GPU finishes
    uint64_t t_now = now_ns();
    if (gpu_ms > cpu_ms + margin && last_sub > 0) {
        double elapsed_ms = (double)(t_now - last_sub) / 1e6;
        double remaining_gpu = gpu_ms - elapsed_ms;
        sleep_target_ms = remaining_gpu - cpu_ms - margin;
        if (!(sleep_target_ms > 0.0 && sleep_target_ms < 50.0)) {
            sleep_target_ms = 0.0;
        }
    }

    // Step 3: Optional target_fps frame pacing, unified in the same sleep.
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

    uint64_t frame_start = now_ns();
    pthread_mutex_lock(&ctx->lock);
    ctx->last_sleep_ms = sleep_target_ms > 0.0 ? sleep_target_ms : 0.0;
    ctx->last_frame_start_ns = frame_start;
    ctx->frames_paced += 1;
    pthread_mutex_unlock(&ctx->lock);
}

void metal_reflex_mark_sim_start(MetalReflexContext *ctx) {
    if (!ctx) return;
    uint64_t t = now_ns();
    pthread_mutex_lock(&ctx->lock);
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
                ctx->last_input_to_gpu_done_ms = (double)(done_ns - sim_start) / 1e6;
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
    pthread_mutex_unlock(&mctx->lock);
}
