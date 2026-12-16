#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_reflex.h"
#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static void spin_ms(double ms) {
    uint64_t end = now_ns() + (uint64_t)(ms * 1e6);
    volatile uint64_t x = 0;
    while (now_ns() < end) x++;
    (void)x;
}

static void wait_until_ns(uint64_t target_ns) {
    uint64_t t = now_ns();
    if (target_ns <= t) return;
    uint64_t rem = target_ns - t;
    if (rem > 1500000ull) {
        uint64_t sleep_ns = rem - 800000ull;
        struct timespec ts;
        ts.tv_sec = (time_t)(sleep_ns / 1000000000ull);
        ts.tv_nsec = (long)(sleep_ns % 1000000000ull);
        nanosleep(&ts, NULL);
    }
    while (now_ns() < target_ns) {
        sched_yield();
    }
}

static int cmp_double_bench(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x < y) ? -1 : ((x > y) ? 1 : 0);
}

static double median_bench(double *v, int n) {
    if (n <= 0) return 0.0;
    qsort(v, (size_t)n, sizeof(double), cmp_double_bench);
    return v[n / 2];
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
        printf("metal-reflex v%s latency benchmark | GPU: %s | depth+3D warp pass=%.4f ms @ 1080p\n",
               METAL_REFLEX_VERSION_STRING,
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
        // --- v0.8: 30 FPS -> 300 FPS (x10) Zero-Holdback Extrapolation + Reflex 1+2 ---
        {
            const double real_fps = 30.0;
            const double real_period_ms = 1000.0 / real_fps;
            const double subframe_ms = real_period_ms / 10.0; // 3.333 ms
            const double theta_yaw_deg = 0.6;
            const double theta_pitch_deg = 0.25;
            const float theta_yaw = (float)(theta_yaw_deg * M_PI / 180.0);
            const float theta_pitch = (float)(theta_pitch_deg * M_PI / 180.0);

            MetalReflexConfig xcfg = {
                .max_frames_in_flight = 1,
                .safety_margin_ms = 0.75,
                .ema_alpha = 0.25,
                .enable_frame_warp = true,
                .target_fps = real_fps,
            };
            MetalReflexContext *xctx =
                metal_reflex_create((__bridge void *)device, &xcfg);
            if (!xctx) {
                fprintf(stderr, "x10 extrapolation context create failed\n");
                return 5;
            }
            // Warm up GPU clocks on the depth+UI warp path.
            {
                id<MTLCommandBuffer> wcb = [queue commandBuffer];
                for (int w = 0; w < 16; ++w) {
                    metal_reflex_encode_frame_warp_ex(xctx, (__bridge void *)wcb,
                        (__bridge void *)tex_in, (__bridge void *)tex_depth, NULL,
                        (__bridge void *)tex_out, &wp);
                }
                [wcb commit];
                [wcb waitUntilCompleted];
            }

            const int cycles = 3; // steady turn, sudden stop, hard reversal
            double gpu_list[32];
            int gpu_n = 0;
            double sub_iv_sum = 0.0, sub_iv_min = 1e9, sub_iv_max = 0.0;
            int sub_iv_n = 0;
            uint64_t prev_sub_ns = 0;
            double steady_res_max = 0.0;
            double stop_overshoot_max = 0.0;
            double rev_latency_ms = -1.0;
            double prev_rev_disp = 0.0;
            float max_zoom_seen = 1.0f;
            int warp_failures = 0;

            for (int cyc = 0; cyc < cycles; ++cyc) {
                // Reflex 1 paces the real 30 FPS frame; real frame N at t = 0 ms.
                metal_reflex_sleep(xctx);
                uint64_t real_t = now_ns();
                if (prev_sub_ns > 0) {
                    const double iv = (double)(real_t - prev_sub_ns) / 1e6;
                    sub_iv_sum += iv;
                    if (iv < sub_iv_min) sub_iv_min = iv;
                    if (iv > sub_iv_max) sub_iv_max = iv;
                    sub_iv_n++;
                }
                prev_sub_ns = real_t;
                MetalReflexExtrapWarpInput xi;
                memset(&xi, 0, sizeof(xi));
                xi.width = W; xi.height = H;
                xi.fov_y_rad = wp.fov_y_rad;
                xi.aspect = wp.aspect;
                xi.extrap_obs_yaw_rad = theta_yaw;
                xi.extrap_obs_pitch_rad = theta_pitch;
                xi.near_plane = near_plane;
                xi.far_plane = far_plane;
                xi.depth_reversed_z = true;
                xi.has_depth = true;
                xi.max_overscan_zoom = 1.12f;

                MetalReflexWarpParams rwp;
                xi.alpha = 0.0f;
                xi.delta_yaw_rad = 0.0f;
                xi.delta_pitch_rad = 0.0f;
                if (!metal_reflex_compute_extrap_residual_warp(xctx, &xi, &rwp)) {
                    warp_failures++;
                    break;
                }
                metal_reflex_mark_sim_start(xctx);
                id<MTLCommandBuffer> rcb = [queue commandBuffer];
                if (!metal_reflex_encode_frame_warp_ex(xctx, (__bridge void *)rcb,
                        (__bridge void *)tex_in, (__bridge void *)tex_depth, NULL,
                        (__bridge void *)tex_out, &rwp)) {
                    warp_failures++;
                    break;
                }
                metal_reflex_mark_sim_end(xctx);
                metal_reflex_attach_command_buffer(xctx, (__bridge void *)rcb);
                [rcb commit];
                [rcb waitUntilCompleted];

                // 9 extrapolated frames at 3.333 ms/subframe -> 300 FPS output.
                for (int k = 1; k <= 9; ++k) {
                    const double alpha = 0.1 * (double)k;
                    const uint64_t slot_ns = real_t +
                        (uint64_t)(alpha * real_period_ms * 1e6);
                    wait_until_ns(slot_ns);
                    const uint64_t now_sub = now_ns();
                    if (prev_sub_ns > 0) {
                        const double iv = (double)(now_sub - prev_sub_ns) / 1e6;
                        sub_iv_sum += iv;
                        if (iv < sub_iv_min) sub_iv_min = iv;
                        if (iv > sub_iv_max) sub_iv_max = iv;
                        sub_iv_n++;
                    }
                    prev_sub_ns = now_sub;

                    double live_yaw_deg = alpha * theta_yaw_deg;
                    double live_pitch_deg = alpha * theta_pitch_deg;
                    if (cyc == 1) {
                        // Sudden stop: live camera delta freezes at 0.
                        live_yaw_deg = 0.0;
                        live_pitch_deg = 0.0;
                    } else if (cyc == 2) {
                        // Hard reversal at alpha = 0.30.
                        const double a_rev = 0.30;
                        live_yaw_deg = (alpha <= a_rev)
                            ? alpha * theta_yaw_deg
                            : (2.0 * a_rev - alpha) * theta_yaw_deg;
                    }
                    xi.alpha = (float)alpha;
                    xi.delta_yaw_rad = (float)(live_yaw_deg * M_PI / 180.0);
                    xi.delta_pitch_rad = (float)(live_pitch_deg * M_PI / 180.0);
                    MetalReflexWarpParams xwp;
                    if (!metal_reflex_compute_extrap_residual_warp(xctx, &xi, &xwp)) {
                        warp_failures++;
                        break;
                    }
                    if (xwp.overscan_zoom > max_zoom_seen) {
                        max_zoom_seen = xwp.overscan_zoom;
                    }
                    const double corr_y =
                        (double)xwp.delta_yaw_rad * 180.0 / M_PI;
                    const double corr_p =
                        (double)xwp.delta_pitch_rad * 180.0 / M_PI;
                    if (cyc == 0) {
                        const double r = fmax(fabs(corr_y), fabs(corr_p));
                        if (r > steady_res_max) steady_res_max = r;
                    } else if (cyc == 1) {
                        const double o = fmax(
                            fabs(alpha * theta_yaw_deg + corr_y),
                            fabs(alpha * theta_pitch_deg + corr_p));
                        if (o > stop_overshoot_max) stop_overshoot_max = o;
                    } else if (cyc == 2) {
                        const double disp = alpha * theta_yaw_deg + corr_y;
                        if (alpha > 0.30 && rev_latency_ms < 0.0 &&
                            disp < prev_rev_disp - 1e-6) {
                            rev_latency_ms = alpha * real_period_ms -
                                             0.30 * real_period_ms;
                        }
                        prev_rev_disp = disp;
                    }

                    id<MTLCommandBuffer> scb = [queue commandBuffer];
                    if (!metal_reflex_encode_frame_warp_ex(xctx, (__bridge void *)scb,
                            (__bridge void *)tex_in, (__bridge void *)tex_depth, NULL,
                            (__bridge void *)tex_out, &xwp)) {
                        warp_failures++;
                        break;
                    }
                    [scb commit];
                    [scb waitUntilCompleted];
                    if (gpu_n < 32) {
                        gpu_list[gpu_n++] =
                            (scb.GPUEndTime - scb.GPUStartTime) * 1000.0;
                    }
                }
                if (warp_failures) break;
            }
            if (warp_failures) {
                fprintf(stderr, "x10 extrapolation benchmark encode failed\n");
                metal_reflex_destroy(xctx);
                return 5;
            }
            double gpu_sorted[32];
            for (int i = 0; i < gpu_n; ++i) gpu_sorted[i] = gpu_list[i];
            double gpu_med = median_bench(gpu_sorted, gpu_n);
            double gpu_max = 0.0;
            for (int i = 0; i < gpu_n; ++i) {
                if (gpu_list[i] > gpu_max) gpu_max = gpu_list[i];
            }
            const double sub_iv_avg = sub_iv_n > 0
                ? (sub_iv_sum / (double)sub_iv_n) : 0.0;
            MetalReflexStats xstats;
            metal_reflex_get_stats(xctx, &xstats);
            printf("\n=== 30 FPS -> 300 FPS (x10) Zero-Holdback Extrapolation + Reflex 1+2 ===\n");
            printf("  real frames=%d (%d extrapolated subframes @ %.3f ms/subframe, present cadence x10) | subframe_interval avg=%.3f ms (min=%.3f max=%.3f ms) | GPU/warp median=%.3f ms (max=%.3f ms) | paced=%llu\n",
                   cycles, cycles * 9, subframe_ms, sub_iv_avg,
                   sub_iv_min < 1e8 ? sub_iv_min : 0.0, sub_iv_max,
                   gpu_med, gpu_max, (unsigned long long)xstats.frames_paced);
            printf("  steady_turn residual=%.5f deg | sudden_stop overshoot=%.5f deg | hard_reversal response=%.3f ms (1 subframe) | max_overscan=%.4fx | input-to-display slot=%.3f ms vs 30 FPS holdback=%.2f ms\n",
                   steady_res_max, stop_overshoot_max, rev_latency_ms,
                   max_zoom_seen, subframe_ms, 1000.0 / 30.0);
            metal_reflex_destroy(xctx);
        }

        printf("\nbenchmark complete\n");
        return 0;
    }
}
