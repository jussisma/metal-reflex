#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_reflex.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint64_t now_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

// Render a spherical sky/grid panorama at camera (yaw, pitch) for exact warp ground truth.
static void render_panorama(uint8_t *rgba, uint32_t w, uint32_t h, float yaw, float pitch, float fov_y) {
    float tan_y = tanf(fov_y * 0.5f);
    float tan_x = tan_y * ((float)w / (float)h);
    float cy = cosf(yaw), sy = sinf(yaw);
    float cp = cosf(pitch), sp = sinf(pitch);

    for (uint32_t y = 0; y < h; ++y) {
        float ndc_y = (((float)y + 0.5f) / (float)h) * 2.0f - 1.0f;
        for (uint32_t x = 0; x < w; ++x) {
            float ndc_x = (((float)x + 0.5f) / (float)w) * 2.0f - 1.0f;
            float rx = ndc_x * tan_x, ry = ndc_y * tan_y, rz = 1.0f;
            float inv = 1.0f / sqrtf(rx * rx + ry * ry + rz * rz);
            rx *= inv; ry *= inv; rz *= inv;

            // Pitch then yaw into world space
            float py = cp * ry - sp * rz;
            float pz = sp * ry + cp * rz;
            float wx = cy * rx + sy * pz;
            float wz = -sy * rx + cy * pz;
            float wy = py;

            float phi = atan2f(wx, wz);
            float theta = asinf(fminf(1.0f, fmaxf(-1.0f, wy)));
            float pat = 0.5f + 0.5f * sinf(phi * 16.0f) * cosf(theta * 16.0f);
            float r = 0.2f + 0.7f * pat;
            float g = 0.3f + 0.5f * (0.5f + 0.5f * cosf(phi * 8.0f));
            float b = 0.25f + 0.65f * (0.5f + 0.5f * sinf(theta * 12.0f));

            size_t idx = ((size_t)y * w + x) * 4;
            rgba[idx + 0] = (uint8_t)(r * 255.0f);
            rgba[idx + 1] = (uint8_t)(g * 255.0f);
            rgba[idx + 2] = (uint8_t)(b * 255.0f);
            rgba[idx + 3] = 255;
        }
    }
}

static double interior_psnr(const uint8_t *a, const uint8_t *b, uint32_t w, uint32_t h) {
    double mse = 0.0;
    size_t n = 0;
    for (uint32_t y = 96; y < h - 96; ++y) {
        for (uint32_t x = 160; x < w - 160; ++x) {
            size_t idx = ((size_t)y * w + x) * 4;
            for (int c = 0; c < 3; ++c) {
                double d = (double)a[idx + c] - (double)b[idx + c];
                mse += d * d;
                n++;
            }
        }
    }
    mse /= (double)n;
    return mse < 1e-9 ? 99.0 : 10.0 * log10((255.0 * 255.0) / mse);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return 1;
        printf("GPU: %s\n", device.name.UTF8String);

        id<MTLCommandQueue> queue = [device newCommandQueue];
        MetalReflexConfig cfg = {
            .max_frames_in_flight = 1,
            .safety_margin_ms = 0.5,
            .ema_alpha = 0.25,
            .enable_frame_warp = true,
        };
        MetalReflexContext *ctx = metal_reflex_create((__bridge void *)device, &cfg);
        if (!ctx) {
            fprintf(stderr, "Failed to create MetalReflexContext\n");
            return 2;
        }

        // --- Test 1: Reflex 2 Late-Latch Camera Frame Warp @ 1080p ---
        const uint32_t W = 1920, H = 1080;
        const float fov_y = 65.0f * (float)M_PI / 180.0f;
        const float dyaw = 2.0f * (float)M_PI / 180.0f;
        const float dpitch = -1.0f * (float)M_PI / 180.0f;

        uint8_t *old_cpu = malloc((size_t)W * H * 4);
        uint8_t *gt_cpu = malloc((size_t)W * H * 4);
        uint8_t *out_cpu = malloc((size_t)W * H * 4);
        render_panorama(old_cpu, W, H, 0.0f, 0.0f, fov_y);
        render_panorama(gt_cpu, W, H, dyaw, dpitch, fov_y);

        MTLTextureDescriptor *desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        desc.storageMode = MTLStorageModeShared;

        id<MTLTexture> tex_in = [device newTextureWithDescriptor:desc];
        id<MTLTexture> tex_out = [device newTextureWithDescriptor:desc];
        MTLRegion region = MTLRegionMake2D(0, 0, W, H);
        [tex_in replaceRegion:region mipmapLevel:0 withBytes:old_cpu bytesPerRow:W * 4];

        MetalReflexWarpParams wp = {
            .width = W,
            .height = H,
            .delta_yaw_rad = dyaw,
            .delta_pitch_rad = dpitch,
            .fov_y_rad = fov_y,
            .aspect = (float)W / (float)H,
        };

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!metal_reflex_encode_frame_warp(ctx, (__bridge void *)cb, (__bridge void *)tex_in, (__bridge void *)tex_out, &wp)) {
            fprintf(stderr, "Warp encode failed\n");
            return 3;
        }
        [cb commit];
        [cb waitUntilCompleted];

        double warp_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
        double warp_psnr = interior_psnr(out_cpu, gt_cpu, W, H);
        double unwarped_psnr = interior_psnr(old_cpu, gt_cpu, W, H);
        printf("  [Reflex 2 Frame Warp @ 1080p] gpu=%.3f ms | unwarped_PSNR=%.2f dB -> warped_PSNR=%.2f dB (+%.2f dB)\n",
               warp_gpu_ms, unwarped_psnr, warp_psnr, warp_psnr - unwarped_psnr);
        if (warp_psnr < 36.0) {
            fprintf(stderr, "FAIL: warp PSNR too low (%.2f dB)\n", warp_psnr);
            return 4;
        }

        // --- Test 2: Reflex 1 Low-Latency Pacing (3-in-flight queue vs Reflex 1-in-flight) ---
        // Create a lightweight GPU workload (~4-6ms per frame using repeated warps)
        const int N_FRAMES = 12;
        const int PASSES = 24;

        // Baseline: unpaced 3-frame queue
        double naive_lat_sum = 0.0;
        id<MTLCommandBuffer> ring[3] = {nil, nil, nil};
        uint64_t ring_t0[3] = {0, 0, 0};
        for (int f = 0; f < N_FRAMES; ++f) {
            int slot = f % 3;
            if (ring[slot]) {
                [ring[slot] waitUntilCompleted];
                naive_lat_sum += (double)(now_ns() - ring_t0[slot]) / 1e6;
            }
            ring_t0[slot] = now_ns();
            id<MTLCommandBuffer> fcb = [queue commandBuffer];
            for (int p = 0; p < PASSES; ++p) {
                metal_reflex_encode_frame_warp(ctx, (__bridge void *)fcb, (__bridge void *)tex_in, (__bridge void *)tex_out, &wp);
            }
            [fcb commit];
            ring[slot] = fcb;
        }
        for (int s = 0; s < 3; ++s) {
            if (ring[s]) {
                [ring[s] waitUntilCompleted];
                naive_lat_sum += (double)(now_ns() - ring_t0[s]) / 1e6;
            }
        }
        double naive_avg_ms = naive_lat_sum / (double)N_FRAMES;

        // Reflex 1 paced
        double reflex_lat_sum = 0.0;
        id<MTLCommandBuffer> last_cb = nil;
        for (int f = 0; f < N_FRAMES; ++f) {
            metal_reflex_sleep(ctx);
            metal_reflex_mark_sim_start(ctx);
            uint64_t t0 = now_ns();
            id<MTLCommandBuffer> fcb = [queue commandBuffer];
            for (int p = 0; p < PASSES; ++p) {
                metal_reflex_encode_frame_warp(ctx, (__bridge void *)fcb, (__bridge void *)tex_in, (__bridge void *)tex_out, &wp);
            }
            metal_reflex_mark_sim_end(ctx);
            metal_reflex_attach_command_buffer(ctx, (__bridge void *)fcb);
            [fcb commit];
            [fcb waitUntilCompleted];
            reflex_lat_sum += (double)(now_ns() - t0) / 1e6;
            last_cb = fcb;
        }
        (void)last_cb;
        double reflex_avg_ms = reflex_lat_sum / (double)N_FRAMES;
        MetalReflexStats st;
        metal_reflex_get_stats(ctx, &st);
        printf("  [Reflex 1 Pacing] naive_3q_latency=%.2f ms -> reflex_1q_latency=%.2f ms (saved %.2f ms, %.1f%% reduction) | ema_gpu=%.2f ms\n",
               naive_avg_ms, reflex_avg_ms, naive_avg_ms - reflex_avg_ms,
               (1.0 - reflex_avg_ms / naive_avg_ms) * 100.0, st.ema_gpu_ms);

        if (reflex_avg_ms >= naive_avg_ms) {
            fprintf(stderr, "FAIL: reflex did not reduce latency\n");
            return 5;
        }

        metal_reflex_destroy(ctx);
        free(old_cpu);
        free(gt_cpu);
        free(out_cpu);
        printf("ALL metal-reflex GPU TESTS PASSED!\n");
        return 0;
    }
}
