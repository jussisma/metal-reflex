#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_reflex.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

static void plane_pattern(float x, float y, float rgb[3]) {
    float a = 0.5f + 0.5f * sinf(x * 2.4f + y * 1.7f);
    float b = 0.5f + 0.5f * sinf(x * 3.1f - y * 2.2f + 1.3f);
    float c = 0.5f + 0.5f * cosf(x * 1.3f + y * 3.3f + 0.7f);
    rgb[0] = 0.15f + 0.8f * a;
    rgb[1] = 0.15f + 0.8f * b;
    rgb[2] = 0.15f + 0.8f * c;
}

// Render a textured plane at z = plane_z from camera pose (yaw, pitch, pos in old-camera coords).
// Matches the shader convention: p_old = R_y(yaw) * R_x(pitch) * p_new + pos.
static void render_plane_view(
    uint8_t *rgba, uint32_t w, uint32_t h,
    float yaw, float pitch, const float pos[3],
    float plane_z, float fov_y
) {
    float tan_y = tanf(fov_y * 0.5f);
    float tan_x = tan_y * ((float)w / (float)h);
    float cy = cosf(yaw), sy = sinf(yaw);
    float cp = cosf(pitch), sp = sinf(pitch);
    float tx = pos ? pos[0] : 0.0f;
    float ty = pos ? pos[1] : 0.0f;
    float tz = pos ? pos[2] : 0.0f;

    for (uint32_t y = 0; y < h; ++y) {
        float ndc_y = (((float)y + 0.5f) / (float)h) * 2.0f - 1.0f;
        for (uint32_t x = 0; x < w; ++x) {
            float ndc_x = (((float)x + 0.5f) / (float)w) * 2.0f - 1.0f;
            float rx = ndc_x * tan_x, ry = ndc_y * tan_y, rz = 1.0f;
            float inv = 1.0f / sqrtf(rx * rx + ry * ry + rz * rz);
            rx *= inv; ry *= inv; rz *= inv;

            float py = cp * ry - sp * rz;
            float pz = sp * ry + cp * rz;
            float dx = cy * rx + sy * pz;
            float dy = py;
            float dz = -sy * rx + cy * pz;

            float s = (plane_z - tz) / fmaxf(dz, 1e-4f);
            float wx = tx + s * dx;
            float wy = ty + s * dy;
            float rgb[3];
            plane_pattern(wx, wy, rgb);

            size_t idx = ((size_t)y * w + x) * 4;
            rgba[idx + 0] = (uint8_t)(fminf(1.0f, fmaxf(0.0f, rgb[0])) * 255.0f);
            rgba[idx + 1] = (uint8_t)(fminf(1.0f, fmaxf(0.0f, rgb[1])) * 255.0f);
            rgba[idx + 2] = (uint8_t)(fminf(1.0f, fmaxf(0.0f, rgb[2])) * 255.0f);
            rgba[idx + 3] = 255;
        }
    }
}

static float ndc_depth_from_z(float z, float n, float f, bool reversed) {
    if (reversed) return (f * n / z - n) / (f - n);
    return (f - f * n / z) / (f - n);
}

static void ui_put(uint8_t *ui, uint32_t w, uint32_t h,
                   int x0, int y0, int x1, int y1,
                   uint8_t r, uint8_t g, uint8_t b) {
    for (int y = y0; y < y1; ++y) {
        if (y < 0 || y >= (int)h) continue;
        for (int x = x0; x < x1; ++x) {
            if (x < 0 || x >= (int)w) continue;
            size_t idx = ((size_t)y * w + (size_t)x) * 4;
            ui[idx + 0] = r;
            ui[idx + 1] = g;
            ui[idx + 2] = b;
            ui[idx + 3] = 255;
        }
    }
}

static void draw_ui(uint8_t *ui, uint32_t w, uint32_t h) {
    memset(ui, 0, (size_t)w * h * 4);
    // Top-left HUD panel with colour blocks.
    ui_put(ui, w, h, 80, 50, 420, 170, 18, 24, 32);
    ui_put(ui, w, h, 88, 58, 240, 100, 250, 210, 40);
    ui_put(ui, w, h, 88, 108, 330, 160, 40, 200, 120);
    ui_put(ui, w, h, 250, 58, 410, 100, 230, 70, 60);
    // Centered reticle cross.
    ui_put(ui, w, h, (int)w / 2 - 72, (int)h / 2 - 4, (int)w / 2 + 72, (int)h / 2 + 4, 255, 245, 245);
    ui_put(ui, w, h, (int)w / 2 - 4, (int)h / 2 - 72, (int)w / 2 + 4, (int)h / 2 + 72, 255, 245, 245);
    ui_put(ui, w, h, (int)w / 2 - 8, (int)h / 2 - 8, (int)w / 2 + 8, (int)h / 2 + 8, 255, 40, 40);
    // Bottom-right minimap with checker content.
    int mx0 = (int)w - 340, my0 = (int)h - 300;
    ui_put(ui, w, h, mx0, my0, mx0 + 280, my0 + 240, 12, 20, 28);
    for (int y = 0; y < 200; y += 20) {
        for (int x = 0; x < 240; x += 20) {
            bool alt = (((x / 20) + (y / 20)) & 1) != 0;
            uint8_t c = alt ? 190 : 90;
            ui_put(ui, w, h, mx0 + 20 + x, my0 + 20 + y,
                   mx0 + 20 + x + 16, my0 + 20 + y + 16,
                   c, (uint8_t)(c / 2 + 60), 255);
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

static double interior_psnr_excluding_ui(
    const uint8_t *a, const uint8_t *b, const uint8_t *ui,
    uint32_t w, uint32_t h, size_t *out_samples
) {
    double mse = 0.0;
    size_t n = 0;
    for (uint32_t y = 96; y < h - 96; ++y) {
        for (uint32_t x = 160; x < w - 160; ++x) {
            size_t idx = ((size_t)y * w + x) * 4;
            if (ui && ui[idx + 3] != 0) continue;
            for (int c = 0; c < 3; ++c) {
                double d = (double)a[idx + c] - (double)b[idx + c];
                mse += d * d;
                n++;
            }
        }
    }
    if (out_samples) *out_samples = n;
    if (n == 0) return 99.0;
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
            .target_fps = 0.0,
        };
        MetalReflexContext *ctx = metal_reflex_create((__bridge void *)device, &cfg);
        if (!ctx) {
            fprintf(stderr, "Failed to create MetalReflexContext\n");
            return 2;
        }

        // --- Test 1: Reflex 2 Late-Latch Rotational Camera Frame Warp @ 1080p ---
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

        // Warm up the pipeline, then average several GPU-timed dispatches.
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!metal_reflex_encode_frame_warp(ctx, (__bridge void *)cb, (__bridge void *)tex_in,
                                                (__bridge void *)tex_out, &wp)) {
                fprintf(stderr, "Warmup warp encode failed\n");
                return 3;
            }
            [cb commit];
            [cb waitUntilCompleted];
        }
        double warp_gpu_sum = 0.0, warp_gpu_max = 0.0;
        const int WARP_TIMING_ITERS = 5;
        for (int i = 0; i < WARP_TIMING_ITERS; ++i) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!metal_reflex_encode_frame_warp(ctx, (__bridge void *)cb, (__bridge void *)tex_in,
                                                (__bridge void *)tex_out, &wp)) {
                fprintf(stderr, "Warp encode failed\n");
                return 3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            double t = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            warp_gpu_sum += t;
            if (t > warp_gpu_max) warp_gpu_max = t;
        }
        double warp_gpu_avg_ms = warp_gpu_sum / (double)WARP_TIMING_ITERS;

        [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
        double warp_psnr = interior_psnr(out_cpu, gt_cpu, W, H);
        double unwarped_psnr = interior_psnr(old_cpu, gt_cpu, W, H);
        printf("  [Reflex 2 Rotational Warp @ 1080p] gpu_avg=%.3f ms (max=%.3f ms) | unwarped_PSNR=%.2f dB -> warped_PSNR=%.2f dB (+%.2f dB)\n",
               warp_gpu_avg_ms, warp_gpu_max, unwarped_psnr, warp_psnr, warp_psnr - unwarped_psnr);
        if (warp_psnr < 50.0) {
            fprintf(stderr, "FAIL: rotational warp PSNR too low (%.2f dB, need >= 50 dB)\n", warp_psnr);
            return 4;
        }
        if (warp_gpu_avg_ms >= 0.25) {
            fprintf(stderr, "FAIL: warp GPU time too high (%.3f ms, need < 0.25 ms)\n", warp_gpu_avg_ms);
            return 4;
        }

        // --- Test 2: Reflex 2 Depth-Aware 3D Warp + Crisp Bit-Exact UI Composite ---
        uint8_t *old_plane = malloc((size_t)W * H * 4);
        uint8_t *gt_plane = malloc((size_t)W * H * 4);
        uint8_t *ui_cpu = malloc((size_t)W * H * 4);
        float *depth_cpu = malloc((size_t)W * H * sizeof(float));
        const float plane_z = 6.0f;
        const float near_plane = 0.1f;
        const float far_plane = 100.0f;
        const float delta_pos[3] = { 0.14f, -0.06f, 0.09f };

        render_plane_view(old_plane, W, H, 0.0f, 0.0f, NULL, plane_z, fov_y);
        render_plane_view(gt_plane, W, H, dyaw, dpitch, delta_pos, plane_z, fov_y);
        draw_ui(ui_cpu, W, H);
        float dval = ndc_depth_from_z(plane_z, near_plane, far_plane, true);
        for (size_t i = 0; i < (size_t)W * H; ++i) depth_cpu[i] = dval;

        MTLTextureDescriptor *depth_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:W height:H mipmapped:NO];
        depth_desc.usage = MTLTextureUsageShaderRead;
        depth_desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex_depth = [device newTextureWithDescriptor:depth_desc];
        [tex_depth replaceRegion:region mipmapLevel:0 withBytes:depth_cpu bytesPerRow:W * 4];

        MTLTextureDescriptor *ui_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
        ui_desc.usage = MTLTextureUsageShaderRead;
        ui_desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex_ui = [device newTextureWithDescriptor:ui_desc];
        [tex_ui replaceRegion:region mipmapLevel:0 withBytes:ui_cpu bytesPerRow:W * 4];

        [tex_in replaceRegion:region mipmapLevel:0 withBytes:old_plane bytesPerRow:W * 4];

        MetalReflexWarpParams wp_depth = {
            .width = W,
            .height = H,
            .delta_yaw_rad = dyaw,
            .delta_pitch_rad = dpitch,
            .fov_y_rad = fov_y,
            .aspect = (float)W / (float)H,
            .delta_pos = { delta_pos[0], delta_pos[1], delta_pos[2] },
            .depth_reversed_z = true,
            .near_plane = near_plane,
            .far_plane = far_plane,
        };

        // Warm up depth+UI pipeline path, then time it.
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!metal_reflex_encode_frame_warp_ex(ctx, (__bridge void *)cb, (__bridge void *)tex_in,
                                                   (__bridge void *)tex_depth, (__bridge void *)tex_ui,
                                                   (__bridge void *)tex_out, &wp_depth)) {
                fprintf(stderr, "Depth warp encode failed\n");
                return 5;
            }
            [cb commit];
            [cb waitUntilCompleted];
        }
        double depth_gpu_sum = 0.0;
        const int DEPTH_TIMING_ITERS = 5;
        for (int i = 0; i < DEPTH_TIMING_ITERS; ++i) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!metal_reflex_encode_frame_warp_ex(ctx, (__bridge void *)cb, (__bridge void *)tex_in,
                                                   (__bridge void *)tex_depth, (__bridge void *)tex_ui,
                                                   (__bridge void *)tex_out, &wp_depth)) {
                fprintf(stderr, "Depth warp encode failed\n");
                return 5;
            }
            [cb commit];
            [cb waitUntilCompleted];
            depth_gpu_sum += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        double depth_gpu_avg_ms = depth_gpu_sum / (double)DEPTH_TIMING_ITERS;

        [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];

        size_t ui_pixels = 0, ui_mismatches = 0;
        size_t world_pixels_changed = 0;
        for (size_t i = 0; i < (size_t)W * H; ++i) {
            size_t idx = i * 4;
            if (ui_cpu[idx + 3] == 255) {
                ui_pixels++;
                if (out_cpu[idx + 0] != ui_cpu[idx + 0] ||
                    out_cpu[idx + 1] != ui_cpu[idx + 1] ||
                    out_cpu[idx + 2] != ui_cpu[idx + 2] ||
                    out_cpu[idx + 3] != ui_cpu[idx + 3]) {
                    ui_mismatches++;
                }
            } else if (out_cpu[idx + 0] != old_plane[idx + 0] ||
                       out_cpu[idx + 1] != old_plane[idx + 1] ||
                       out_cpu[idx + 2] != old_plane[idx + 2]) {
                world_pixels_changed++;
            }
        }
        size_t world_samples = 0;
        double depth_psnr = interior_psnr_excluding_ui(out_cpu, gt_plane, ui_cpu, W, H, &world_samples);
        double depth_unwarped_psnr = interior_psnr_excluding_ui(old_plane, gt_plane, ui_cpu, W, H, NULL);
        printf("  [Reflex 2 Depth+UI Warp @ 1080p] gpu_avg=%.3f ms | world_PSNR=%.2f dB (unwarped %.2f dB, +%.2f dB) | UI opaque_pixels=%zu mismatches=%zu (bit-exact) | world_pixels_changed=%zu\n",
               depth_gpu_avg_ms, depth_psnr, depth_unwarped_psnr, depth_psnr - depth_unwarped_psnr,
               ui_pixels, ui_mismatches, world_pixels_changed);
        if (ui_pixels < 1000 || ui_mismatches != 0) {
            fprintf(stderr, "FAIL: UI overlay not preserved bit-exactly (opaque=%zu mismatches=%zu)\n",
                    ui_pixels, ui_mismatches);
            return 5;
        }
        if (depth_psnr < 35.0 || depth_psnr <= depth_unwarped_psnr + 2.0) {
            fprintf(stderr, "FAIL: depth-aware warp PSNR too low (%.2f dB vs unwarped %.2f dB)\n",
                    depth_psnr, depth_unwarped_psnr);
            return 5;
        }
        if (world_pixels_changed < 10000) {
            fprintf(stderr, "FAIL: world pixels did not warp (changed=%zu)\n", world_pixels_changed);
            return 5;
        }

        // --- Test 3: Reflex 1 Low-Latency Pacing (3-in-flight queue vs Reflex 1-in-flight) ---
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
        }
        double reflex_avg_ms = reflex_lat_sum / (double)N_FRAMES;
        MetalReflexStats st;
        metal_reflex_get_stats(ctx, &st);
        printf("  [Reflex 1 Pacing] naive_3q_latency=%.2f ms -> reflex_1q_latency=%.2f ms (saved %.2f ms, %.1f%% reduction)\n",
               naive_avg_ms, reflex_avg_ms, naive_avg_ms - reflex_avg_ms,
               (1.0 - reflex_avg_ms / naive_avg_ms) * 100.0);
        printf("  [Reflex 1 Stats] ema_cpu=%.3f ms p90_cpu=%.3f ms | ema_gpu=%.3f ms p90_gpu=%.3f ms | in->submit=%.3f ms submit->gpu_done=%.3f ms in->gpu_done=%.3f ms | paced=%llu warped=%llu\n",
               st.ema_cpu_sim_ms, st.p90_cpu_sim_ms, st.ema_gpu_ms, st.p90_gpu_ms,
               st.last_input_to_submit_ms, st.last_submit_to_gpu_done_ms, st.last_input_to_gpu_done_ms,
               (unsigned long long)st.frames_paced, (unsigned long long)st.frames_warped);

        if (reflex_avg_ms >= naive_avg_ms) {
            fprintf(stderr, "FAIL: reflex did not reduce latency\n");
            return 6;
        }
        if (!(st.p90_cpu_sim_ms > 0.0) || !(st.p90_gpu_ms > 0.0) ||
            !(st.last_input_to_submit_ms > 0.0) ||
            !(st.last_submit_to_gpu_done_ms > 0.0) ||
            !(st.last_input_to_gpu_done_ms > 0.0)) {
            fprintf(stderr, "FAIL: v0.2 stats not populated\n");
            return 6;
        }

        // --- Test 4: Reflex 1 target_fps frame pacing cap sanity ---
        const double target_fps = 120.0;
        const double expected_period_ms = 1000.0 / target_fps;
        const int CAP_FRAMES = 12;
        MetalReflexConfig cap_cfg = {
            .max_frames_in_flight = 1,
            .safety_margin_ms = 0.5,
            .ema_alpha = 0.25,
            .enable_frame_warp = false,
            .target_fps = target_fps,
        };
        MetalReflexContext *cap_ctx = metal_reflex_create((__bridge void *)device, &cap_cfg);
        if (!cap_ctx) {
            fprintf(stderr, "Failed to create target_fps context\n");
            return 7;
        }
        uint64_t first_t = 0, prev_t = 0;
        double interval_sum = 0.0, interval_min = 1e9, interval_max = 0.0;
        for (int f = 0; f < CAP_FRAMES; ++f) {
            metal_reflex_sleep(cap_ctx);
            uint64_t t = now_ns();
            if (f == 0) {
                first_t = t;
            } else {
                double iv = (double)(t - prev_t) / 1e6;
                interval_sum += iv;
                if (iv < interval_min) interval_min = iv;
                if (iv > interval_max) interval_max = iv;
            }
            prev_t = t;
            metal_reflex_mark_sim_start(cap_ctx);
            uint64_t spin_end = now_ns() + 200000; // ~0.2 ms simulated CPU work
            volatile uint64_t spin = 0;
            while (now_ns() < spin_end) spin++;
            (void)spin;
            metal_reflex_mark_sim_end(cap_ctx);
        }
        double avg_interval = interval_sum / (double)(CAP_FRAMES - 1);
        double total_span_ms = (double)(prev_t - first_t) / 1e6;
        MetalReflexStats cap_st;
        metal_reflex_get_stats(cap_ctx, &cap_st);
        printf("  [Reflex 1 target_fps=%.0f] avg_interval=%.3f ms (target %.3f ms, min=%.3f ms, max=%.3f ms, %d frames span=%.2f ms) | p90_cpu=%.3f ms\n",
               target_fps, avg_interval, expected_period_ms, interval_min, interval_max,
               CAP_FRAMES, total_span_ms, cap_st.p90_cpu_sim_ms);
        if (!(avg_interval >= expected_period_ms * 0.95 &&
              avg_interval <= expected_period_ms * 1.5 &&
              interval_min >= expected_period_ms * 0.85)) {
            fprintf(stderr, "FAIL: target_fps pacing out of sane range (avg %.3f ms, target %.3f ms)\n",
                    avg_interval, expected_period_ms);
            return 7;
        }
        metal_reflex_destroy(cap_ctx);

        metal_reflex_destroy(ctx);
        free(old_cpu);
        free(gt_cpu);
        free(out_cpu);
        free(old_plane);
        free(gt_plane);
        free(ui_cpu);
        free(depth_cpu);
        printf("ALL metal-reflex GPU TESTS PASSED!\n");
        return 0;
    }
}
