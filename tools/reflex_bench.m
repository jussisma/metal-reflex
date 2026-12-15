#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_reflex.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t now_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static void spin_ms(double ms) {
    uint64_t end = now_ns() + (uint64_t)(ms * 1e6);
    volatile uint64_t x = 0;
    while (now_ns() < end) x++;
    (void)x;
}

typedef struct ModeResult {
    MetalReflexStats stats;
    double avg_frame_ms;
} ModeResult;

static bool run_frame_burst(
    MetalReflexContext *ctx,
    id<MTLCommandQueue> queue,
    id<MTLTexture> tex_in,
    id<MTLTexture> tex_depth,
    id<MTLTexture> tex_out,
    const MetalReflexWarpParams *wp,
    MetalReflexMode mode,
    int frames,
    int passes,
    double cpu_sim_ms
) {
    id<MTLCommandBuffer> ring[3] = {nil, nil, nil};
    id<MTLCommandBuffer> submitted[96] = {nil};
    if (frames > 96) frames = 96;
    int ring_slot = 0;
    for (int f = 0; f < frames; ++f) {
        if (mode == METAL_REFLEX_MODE_OFF && ring[ring_slot]) {
            [ring[ring_slot] waitUntilCompleted];
        }
        metal_reflex_sleep(ctx);
        metal_reflex_mark_sim_start(ctx);
        if (cpu_sim_ms > 0.0) spin_ms(cpu_sim_ms);
        id<MTLCommandBuffer> fcb = [queue commandBuffer];
        for (int p = 0; p < passes; ++p) {
            if (!metal_reflex_encode_frame_warp_ex(ctx, (__bridge void *)fcb,
                    (__bridge void *)tex_in, (__bridge void *)tex_depth, NULL,
                    (__bridge void *)tex_out, wp)) {
                return false;
            }
        }
        metal_reflex_mark_sim_end(ctx);
        metal_reflex_attach_command_buffer(ctx, (__bridge void *)fcb);
        [fcb commit];
        submitted[f] = fcb;
        if (mode == METAL_REFLEX_MODE_OFF) {
            ring[ring_slot] = fcb;
            ring_slot = (ring_slot + 1) % 3;
        }
    }
    for (int f = 0; f < frames; ++f) {
        if (submitted[f]) [submitted[f] waitUntilCompleted];
    }
    return true;
}

static bool run_mode(
    id<MTLDevice> device,
    id<MTLCommandQueue> queue,
    id<MTLTexture> tex_in,
    id<MTLTexture> tex_depth,
    id<MTLTexture> tex_out,
    const MetalReflexWarpParams *wp,
    MetalReflexMode mode,
    int frames,
    int passes,
    double cpu_sim_ms,
    ModeResult *out
) {
    MetalReflexConfig cfg = {
        .max_frames_in_flight = (mode == METAL_REFLEX_MODE_OFF) ? 3u : 2u,
        .safety_margin_ms = 1.5,
        .ema_alpha = 0.25,
        .enable_frame_warp = true,
        .target_fps = 0.0,
    };
    MetalReflexContext *ctx = metal_reflex_create((__bridge void *)device, &cfg);
    if (!ctx) return false;
    metal_reflex_set_mode(ctx, mode);

    const int WARMUP_FRAMES = 6;
    if (!run_frame_burst(ctx, queue, tex_in, tex_depth, tex_out, wp, mode,
                         WARMUP_FRAMES, passes, cpu_sim_ms)) {
        fprintf(stderr, "warmup warp encode failed\n");
        metal_reflex_destroy(ctx);
        return false;
    }
    metal_reflex_reset_latency_stats(ctx);
    uint64_t wall_start = now_ns();
    if (!run_frame_burst(ctx, queue, tex_in, tex_depth, tex_out, wp, mode,
                         frames, passes, cpu_sim_ms)) {
        fprintf(stderr, "warp encode failed\n");
        metal_reflex_destroy(ctx);
        return false;
    }
    double wall_ms = (double)(now_ns() - wall_start) / 1e6;
    metal_reflex_get_stats(ctx, &out->stats);
    out->avg_frame_ms = wall_ms / (double)frames;
    metal_reflex_destroy(ctx);
    return true;
}

static double measure_gpu_ms(
    MetalReflexContext *ctx,
    id<MTLCommandQueue> queue,
    id<MTLTexture> tex_in,
    id<MTLTexture> tex_depth,
    id<MTLTexture> tex_out,
    const MetalReflexWarpParams *wp,
    int passes
) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    for (int p = 0; p < passes; ++p) {
        metal_reflex_encode_frame_warp_ex(ctx, (__bridge void *)cb,
            (__bridge void *)tex_in, (__bridge void *)tex_depth, NULL,
            (__bridge void *)tex_out, wp);
    }
    [cb commit];
    [cb waitUntilCompleted];
    return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "No Metal device available\n");
            return 1;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        const uint32_t W = 1920, H = 1080;

        MTLTextureDescriptor *desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:W height:H mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex_in = [device newTextureWithDescriptor:desc];
        id<MTLTexture> tex_out = [device newTextureWithDescriptor:desc];
        MTLTextureDescriptor *depth_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                               width:W height:H mipmapped:NO];
        depth_desc.usage = MTLTextureUsageShaderRead;
        depth_desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex_depth = [device newTextureWithDescriptor:depth_desc];
        if (!tex_in || !tex_out || !tex_depth) {
            fprintf(stderr, "Failed to allocate textures\n");
            return 2;
        }
        const float near_plane = 0.1f, far_plane = 100.0f, plane_z = 6.0f;
        const float depth_val = (far_plane * near_plane / plane_z - near_plane) /
                                (far_plane - near_plane);
        float *depth_row = malloc((size_t)W * sizeof(float));
        if (!depth_row) return 2;
        for (uint32_t x = 0; x < W; ++x) depth_row[x] = depth_val;
        for (uint32_t y = 0; y < H; ++y) {
            [tex_depth replaceRegion:MTLRegionMake2D(0, (NSUInteger)y, W, 1)
                         mipmapLevel:0 withBytes:depth_row bytesPerRow:W * 4];
        }
        free(depth_row);

        MetalReflexWarpParams wp;
        memset(&wp, 0, sizeof(wp));
        wp.width = W;
        wp.height = H;
        wp.delta_yaw_rad = 1.0f * (float)M_PI / 180.0f;
        wp.delta_pitch_rad = -0.5f * (float)M_PI / 180.0f;
        wp.fov_y_rad = 65.0f * (float)M_PI / 180.0f;
        wp.aspect = (float)W / (float)H;
        wp.delta_pos[0] = 0.04f;
        wp.delta_pos[1] = -0.02f;
        wp.delta_pos[2] = 0.01f;
        wp.depth_reversed_z = true;
        wp.near_plane = near_plane;
        wp.far_plane = far_plane;

        // Calibrate the synthetic GPU workload with a linear fit of GPU time vs
        // warp-pass count, then verify each target frame budget directly.
        const int target_fps_list[2] = { 30, 60 };
        int calibrated_passes[2] = { 1, 1 };
        double calibrated_workload_ms[2] = { 0.0, 0.0 };
        double per_pass_ms = 0.0;
        {
            MetalReflexConfig cfg = {
                .max_frames_in_flight = 1,
                .safety_margin_ms = 0.75,
                .ema_alpha = 0.25,
                .enable_frame_warp = true,
                .target_fps = 0.0,
            };
            MetalReflexContext *cctx = metal_reflex_create((__bridge void *)device, &cfg);
            if (!cctx) return 3;
            // Warm-up.
            measure_gpu_ms(cctx, queue, tex_in, tex_depth, tex_out, &wp, 16);
            measure_gpu_ms(cctx, queue, tex_in, tex_depth, tex_out, &wp, 16);
            const int P1 = 64, P2 = 256;
            double sum1 = 0.0, sum2 = 0.0;
            for (int k = 0; k < 3; ++k) {
                sum1 += measure_gpu_ms(cctx, queue, tex_in, tex_depth, tex_out, &wp, P1);
                sum2 += measure_gpu_ms(cctx, queue, tex_in, tex_depth, tex_out, &wp, P2);
            }
            double t1 = sum1 / 3.0, t2 = sum2 / 3.0;
            per_pass_ms = (t2 - t1) / (double)(P2 - P1);
            double intercept_ms = t1 - per_pass_ms * (double)P1;
            if (!(per_pass_ms > 0.0)) {
                per_pass_ms = 0.035;
                intercept_ms = 0.0;
            }
            for (int fi = 0; fi < 2; ++fi) {
                double target_ms = 1000.0 / (double)target_fps_list[fi];
                int passes = (int)lround((target_ms - intercept_ms) / per_pass_ms);
                if (passes < 1) passes = 1;
                if (passes > 4000) passes = 4000;
                double actual = measure_gpu_ms(cctx, queue, tex_in, tex_depth, tex_out, &wp, passes);
                for (int it = 0; it < 2 && actual > 0.0; ++it) {
                    double scale = target_ms / actual;
                    if (scale > 0.5 && scale < 2.0) {
                        passes = (int)lround((double)passes * scale);
                        if (passes < 1) passes = 1;
                        if (passes > 4000) passes = 4000;
                    }
                    actual = measure_gpu_ms(cctx, queue, tex_in, tex_depth, tex_out, &wp, passes);
                }
                calibrated_passes[fi] = passes;
                calibrated_workload_ms[fi] = actual;
            }
            metal_reflex_destroy(cctx);
        }
        printf("metal-reflex v0.5 latency benchmark | GPU: %s | depth+3D warp pass=%.4f ms @ 1080p\n",
               device.name.UTF8String, per_pass_ms);

        const char *mode_names[4] = {
            "OFF(3q)", "ON", "ON_PLUS_BOOST", "ULTRA_LOW_LAT"
        };
        const MetalReflexMode modes[4] = {
            METAL_REFLEX_MODE_OFF,
            METAL_REFLEX_MODE_ON,
            METAL_REFLEX_MODE_ON_PLUS_BOOST,
            METAL_REFLEX_MODE_ULTRA_LOW_LATENCY
        };
        const double cpu_sim_ms = 0.5;

        for (int fi = 0; fi < 2; ++fi) {
            const int target_fps = target_fps_list[fi];
            const double frame_budget_ms = 1000.0 / (double)target_fps;
            const int passes = calibrated_passes[fi];
            const double workload_ms = calibrated_workload_ms[fi];
            const int frames = (target_fps == 30) ? 24 : 36;
            printf("\n=== Controlled %d FPS workload (budget %.2f ms, measured %.2f ms GPU/frame, %d warp passes, %d frames, CPU sim %.2f ms, safety_margin %.2f ms) ===\n",
                   target_fps, frame_budget_ms, workload_ms, passes, frames, cpu_sim_ms, 1.5);
            for (int mi = 0; mi < 4; ++mi) {
                ModeResult res;
                memset(&res, 0, sizeof(res));
                if (!run_mode(device, queue, tex_in, tex_depth, tex_out, &wp, modes[mi],
                              frames, passes, cpu_sim_ms, &res)) {
                    fprintf(stderr, "Benchmark run failed\n");
                    return 4;
                }
                const MetalReflexStats *st = &res.stats;
                printf("  %-14s p50=%7.3f ms  p95=%7.3f ms  p99=%7.3f ms  min=%7.3f ms | avg_frame=%6.2f ms | gpu=%.3f cpu=%.3f ms\n",
                       mode_names[mi], st->p50_latency_ms, st->p95_latency_ms,
                       st->p99_latency_ms, st->min_latency_ms, res.avg_frame_ms,
                       st->ema_gpu_ms, st->ema_cpu_sim_ms);
            }
        }
        printf("\nbenchmark complete\n");
        return 0;
    }
}
