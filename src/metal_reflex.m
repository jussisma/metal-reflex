#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_reflex.h"
#include <mach/mach_time.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct ReflexWarpUniforms {
    uint32_t width;
    uint32_t height;
    float delta_yaw_rad;
    float delta_pitch_rad;
    float tan_half_fov_x;
    float tan_half_fov_y;
} ReflexWarpUniforms;

struct MetalReflexContext {
    id<MTLDevice> device;
    id<MTLSharedEvent> gpu_event;
    id<MTLComputePipelineState> pso_warp;
    MetalReflexConfig config;
    pthread_mutex_t lock;

    uint64_t next_signal;
    uint64_t last_sim_start_ns;
    uint64_t pending_sim_start_ns;
    uint64_t last_submit_ns;

    double ema_cpu_sim_ms;
    double ema_gpu_ms;
    double last_sleep_ms;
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

static NSString *load_warp_shader(void) {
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

MetalReflexContext *metal_reflex_create(void *mtl_device, const MetalReflexConfig *config) {
    if (!mtl_device || !config) return NULL;
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
        id<MTLSharedEvent> ev = [device newSharedEvent];
        if (!ev) return NULL;

        id<MTLComputePipelineState> pso = nil;
        if (config->enable_frame_warp) {
            NSError *err = nil;
            NSString *src = load_warp_shader();
            if (!src) {
                fprintf(stderr, "[metal-reflex] missing shaders/reflex_warp.metal\n");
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
        }

        MetalReflexContext *ctx = (MetalReflexContext *)calloc(1, sizeof(MetalReflexContext));
        ctx->device = device;
        ctx->gpu_event = ev;
        ctx->pso_warp = pso;
        ctx->config = *config;
        if (ctx->config.max_frames_in_flight == 0) ctx->config.max_frames_in_flight = 1;
        if (ctx->config.ema_alpha <= 0.0 || ctx->config.ema_alpha > 1.0) ctx->config.ema_alpha = 0.25;
        if (ctx->config.safety_margin_ms <= 0.0) ctx->config.safety_margin_ms = 0.75;
        pthread_mutex_init(&ctx->lock, NULL);
        return ctx;
    }
}

void metal_reflex_destroy(MetalReflexContext *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->pso_warp = nil;
        ctx->gpu_event = nil;
        ctx->device = nil;
        free(ctx);
    }
}

void metal_reflex_sleep(MetalReflexContext *ctx) {
    if (!ctx) return;

    uint64_t wait_val = 0;
    double sleep_target_ms = 0.0;

    pthread_mutex_lock(&ctx->lock);
    if (ctx->next_signal >= ctx->config.max_frames_in_flight) {
        wait_val = ctx->next_signal - ctx->config.max_frames_in_flight + 1;
    }
    double gpu_ms = ctx->ema_gpu_ms;
    double cpu_ms = ctx->ema_cpu_sim_ms;
    uint64_t last_sub = ctx->last_submit_ns;
    double margin = ctx->config.safety_margin_ms;
    pthread_mutex_unlock(&ctx->lock);

    // Step 1: Hard cap in-flight frames via MTLSharedEvent
    if (wait_val > 0) {
        while (ctx->gpu_event.signaledValue < wait_val) {
            sleep_ms_precise(0.15);
        }
    }

    // Step 2: Adaptive late-latch sleep so CPU starts just in time before GPU finishes
    if (gpu_ms > cpu_ms + margin && last_sub > 0) {
        double elapsed_ms = (double)(now_ns() - last_sub) / 1e6;
        double remaining_gpu = gpu_ms - elapsed_ms;
        sleep_target_ms = remaining_gpu - cpu_ms - margin;
        if (sleep_target_ms > 0.0 && sleep_target_ms < 50.0) {
            sleep_ms_precise(sleep_target_ms);
        } else {
            sleep_target_ms = 0.0;
        }
    }

    pthread_mutex_lock(&ctx->lock);
    ctx->last_sleep_ms = sleep_target_ms;
    ctx->frames_paced += 1;
    pthread_mutex_unlock(&ctx->lock);
}

void metal_reflex_mark_sim_start(MetalReflexContext *ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->lock);
    ctx->last_sim_start_ns = now_ns();
    ctx->pending_sim_start_ns = ctx->last_sim_start_ns;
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
    }
    pthread_mutex_unlock(&ctx->lock);
}

void metal_reflex_attach_command_buffer(MetalReflexContext *ctx, void *mtl_command_buffer) {
    if (!ctx || !mtl_command_buffer) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_command_buffer;

        pthread_mutex_lock(&ctx->lock);
        ctx->next_signal += 1;
        uint64_t sig = ctx->next_signal;
        uint64_t sim_start = ctx->pending_sim_start_ns;
        ctx->last_submit_ns = now_ns();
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
            }
            if (sim_start > 0 && done_ns >= sim_start) {
                ctx->last_input_to_gpu_done_ms = (double)(done_ns - sim_start) / 1e6;
            }
            pthread_mutex_unlock(&ctx->lock);
        }];
    }
}

bool metal_reflex_encode_frame_warp(
    MetalReflexContext *ctx,
    void *mtl_command_buffer,
    void *color_in,
    void *color_out,
    const MetalReflexWarpParams *params
) {
    if (!ctx || !ctx->pso_warp || !mtl_command_buffer || !color_in || !color_out || !params) {
        return false;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_command_buffer;
        float tan_y = tanf(params->fov_y_rad * 0.5f);
        float tan_x = tan_y * (params->aspect > 0.0f ? params->aspect : ((float)params->width / (float)params->height));
        ReflexWarpUniforms u = {
            .width = params->width,
            .height = params->height,
            .delta_yaw_rad = params->delta_yaw_rad,
            .delta_pitch_rad = params->delta_pitch_rad,
            .tan_half_fov_x = tan_x,
            .tan_half_fov_y = tan_y,
        };
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_warp];
        [enc setTexture:(__bridge id<MTLTexture>)color_in atIndex:0];
        [enc setTexture:(__bridge id<MTLTexture>)color_out atIndex:1];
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
    pthread_mutex_unlock(&mctx->lock);
}
