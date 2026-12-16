#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_reflex.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sched.h>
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

static float ndc_depth_from_z(float z, float n, float f, bool reversed);

// Render a textured plane at z = plane_z from camera pose (yaw, pitch, pos in old-camera coords).
// Matches the shader convention: p_old = R_y(yaw) * R_x(pitch) * p_new + pos.
// When depth_ndc != NULL, also writes the matching view-space depth buffer for the frame.
static void render_plane_view_ex(
    uint8_t *rgba, float *depth_ndc, uint32_t w, uint32_t h,
    float yaw, float pitch, const float pos[3],
    float plane_z, float fov_y, float near_p, float far_p, bool reversed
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
            if (depth_ndc) {
                depth_ndc[(size_t)y * w + x] = ndc_depth_from_z(
                    fmaxf(s * rz, 1e-4f), near_p, far_p, reversed);
            }
        }
    }
}

static void render_plane_view(
    uint8_t *rgba, uint32_t w, uint32_t h,
    float yaw, float pitch, const float pos[3],
    float plane_z, float fov_y
) {
    render_plane_view_ex(rgba, NULL, w, h, yaw, pitch, pos, plane_z, fov_y, 0.0f, 0.0f, false);
}

static float ndc_depth_from_z(float z, float n, float f, bool reversed) {
    if (reversed) return (f * n / z - n) / (f - n);
    return (f - f * n / z) / (f - n);
}

static double shape_stick_ref(double x, double dz, double gamma) {
    if (dz <= 0.0 && gamma == 1.0) return x;
    double ax = fabs(x);
    if (ax <= dz) return 0.0;
    double u = (ax - dz) / fmax(1.0 - dz, 1e-9);
    if (u > 1.0) u = 1.0;
    double p = pow(u, gamma);
    return (x < 0.0) ? -p : p;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x < y) ? -1 : ((x > y) ? 1 : 0);
}

static double median_double(double *v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    return v[n / 2];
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

static void bg_pattern(float x, float y, float rgb[3]) {
    float a = 0.5f + 0.5f * sinf(x * 2.4f + y * 1.7f);
    float b = 0.5f + 0.5f * sinf(x * 3.1f - y * 2.2f + 1.3f);
    float c = 0.5f + 0.5f * cosf(x * 1.3f + y * 3.3f + 0.7f);
    rgb[0] = 0.08f + 0.22f * a;
    rgb[1] = 0.35f + 0.50f * b;
    rgb[2] = 0.35f + 0.50f * c;
}

// Scene fixed in old-camera coordinates: patterned background plane at z=10,
// solid red foreground card at z=4 spanning x in [-1,1], y in [-0.7,0.7].
// Camera pose: p_old = R_y(yaw) * R_x(pitch) * p_new + pos.
static void render_fg_scene(
    uint8_t *rgba, float *depth_ndc, uint32_t w, uint32_t h,
    float yaw, float pitch, const float pos[3],
    float fov_y, float near_p, float far_p
) {
    const float tan_y = tanf(fov_y * 0.5f);
    const float tan_x = tan_y * ((float)w / (float)h);
    const float cy = cosf(yaw), sy = sinf(yaw);
    const float cp = cosf(pitch), sp = sinf(pitch);
    const float px = pos[0], py = pos[1], pz = pos[2];

    for (uint32_t y = 0; y < h; ++y) {
        float ndc_y = (((float)y + 0.5f) / (float)h) * 2.0f - 1.0f;
        for (uint32_t x = 0; x < w; ++x) {
            float ndc_x = (((float)x + 0.5f) / (float)w) * 2.0f - 1.0f;
            float rx = ndc_x * tan_x, ry = ndc_y * tan_y, rz = 1.0f;
            float inv = 1.0f / sqrtf(rx * rx + ry * ry + rz * rz);
            rx *= inv; ry *= inv; rz *= inv;

            float qy = cp * ry - sp * rz;
            float qz = sp * ry + cp * rz;
            float dx = cy * rx + sy * qz;
            float dy = qy;
            float dz = -sy * rx + cy * qz;

            float z_hit = far_p;
            float rgb[3] = { 0.0f, 0.0f, 0.0f };

            // Background plane at world z = 10.
            if (fabsf(dz) > 1e-6f) {
                float s = (10.0f - pz) / dz;
                if (s > 1e-4f) {
                    float wx = px + s * dx;
                    float wy = py + s * dy;
                    z_hit = pz + s * dz;
                    bg_pattern(wx, wy, rgb);
                }
            }
            // Foreground card plane at world z = 4.
            if (fabsf(dz) > 1e-6f) {
                float s = (4.0f - pz) / dz;
                if (s > 1e-4f) {
                    float wx = px + s * dx;
                    float wy = py + s * dy;
                    if (fabsf(wx) <= 1.0f && fabsf(wy) <= 0.7f && z_hit > 4.0f) {
                        z_hit = 4.0f;
                        rgb[0] = 0.92f; rgb[1] = 0.06f; rgb[2] = 0.06f;
                    }
                }
            }

            size_t idx = ((size_t)y * w + x) * 4;
            rgba[idx + 0] = (uint8_t)(fminf(1.0f, fmaxf(0.0f, rgb[0])) * 255.0f);
            rgba[idx + 1] = (uint8_t)(fminf(1.0f, fmaxf(0.0f, rgb[1])) * 255.0f);
            rgba[idx + 2] = (uint8_t)(fminf(1.0f, fmaxf(0.0f, rgb[2])) * 255.0f);
            rgba[idx + 3] = 255;
            if (depth_ndc) {
                depth_ndc[(size_t)y * w + x] = ndc_depth_from_z(z_hit, near_p, far_p, true);
            }
        }
    }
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

// Build a synthetic rotating-camera MV + reversed-Z depth pair for the MV
// estimator / auto foreground-lock detection tests.
static void render_mv_scene(
    float *mv, float *depth, uint32_t w, uint32_t h,
    float yaw, float pitch, float fov_y, float aspect,
    bool has_char, float fg_z, float bg_z,
    float near_p, float far_p
) {
    const float tan_y = tanf(fov_y * 0.5f);
    const float tan_x = tan_y * aspect;
    const float cy = cosf(yaw), sy = sinf(yaw);
    const float cp = cosf(pitch), sp = sinf(pitch);
    for (uint32_t y = 0; y < h; ++y) {
        const float cur_v = ((float)y + 0.5f) / (float)h;
        const float ndc_y = cur_v * 2.0f - 1.0f;
        for (uint32_t x = 0; x < w; ++x) {
            const float cur_u = ((float)x + 0.5f) / (float)w;
            const float ndc_x = cur_u * 2.0f - 1.0f;
            float rx = ndc_x * tan_x, ry = ndc_y * tan_y, rz = 1.0f;
            float inv = 1.0f / sqrtf(rx * rx + ry * ry + rz * rz);
            rx *= inv; ry *= inv; rz *= inv;
            const float qy = cp * ry - sp * rz;
            const float qz = sp * ry + cp * rz;
            const float dx = cy * rx + sy * qz;
            const float dy = qy;
            const float dz = -sy * rx + cy * qz;
            const float old_u = ((dx / dz) / tan_x) * 0.5f + 0.5f;
            const float old_v = ((dy / dz) / tan_y) * 0.5f + 0.5f;
            const size_t p = (size_t)y * w + x;
            mv[p * 2 + 0] = (old_u - cur_u) * (float)w;
            mv[p * 2 + 1] = (old_v - cur_v) * (float)h;
            bool in_char = has_char &&
                (cur_u >= 0.40f && cur_u <= 0.60f &&
                 cur_v >= 0.35f && cur_v <= 0.80f);
            depth[p] = ndc_depth_from_z(in_char ? fg_z : bg_z,
                                        near_p, far_p, true);
        }
    }
}

// --- v1.0 Test 17 synthetic sloped-road + screen-anchored character helpers ---
// Road plane in camera space: y = plane_a + plane_b * z (downward +y), which
// reaches z = 1.8 m at the bottom of the frame and z = 30 m near the horizon.
static float road_smoothstep(float e0, float e1, float x) {
    float t = (x - e0) / (e1 - e0);
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    return t * t * (3.0f - 2.0f * t);
}

static void road_paint(float x, float z, float rgb[3]) {
    // Textured dark asphalt.
    const float n1 = 0.5f + 0.5f * sinf(x * 3.7f + z * 1.9f);
    const float n2 = 0.5f + 0.5f * sinf(x * 8.1f - z * 4.3f + 1.7f);
    const float asph = 0.24f + 0.09f * n1 + 0.05f * n2;
    // Continuous bright white painted lane lines running across z = 4 m.
    const float lane_x[3] = { -2.6f, 0.0f, 2.6f };
    float line = 0.0f;
    for (int i = 0; i < 3; ++i) {
        const float dx = fabsf(x - lane_x[i]);
        const float m = 1.0f - road_smoothstep(0.16f, 0.28f, dx);
        if (m > line) line = m;
    }
    float r = asph + line * (0.93f - asph);
    float g = asph * 1.02f + line * (0.94f - asph * 1.02f);
    float b = asph * 1.04f + line * (0.92f - asph * 1.04f);
    rgb[0] = r;
    rgb[1] = g;
    rgb[2] = b;
}

static bool road_plane_hit(
    float dx, float dy, float dz, float a, float b,
    float *out_z, float *out_x
) {
    const float denom = dy - b * dz;
    if (!(denom > 1e-4f)) return false;
    const float s = a / denom;
    if (!(s > 0.0f)) return false;
    const float z = s * dz;
    if (!(z >= 0.5f && z <= 30.0f)) return false;
    if (out_z) *out_z = z;
    if (out_x) *out_x = s * dx;
    return true;
}

static void road_sky_color(float dy, float dz, float rgb[3]) {
    const float slope = dy / fmaxf(fabsf(dz), 1e-4f);
    float t = 0.5f - 0.35f * slope;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    rgb[0] = 0.08f + 0.10f * t;
    rgb[1] = 0.20f + 0.22f * t;
    rgb[2] = 0.40f + 0.30f * t;
}

static void road_char_color(uint32_t x, uint32_t y, float rgb[3]) {
    rgb[0] = (float)(212 + (int)((x + y) & 7)) / 255.0f;
    rgb[1] = 35.0f / 255.0f;
    rgb[2] = 30.0f / 255.0f;
}

// Render the continuous sloped road + central screen-anchored character.
// When mv != NULL, also emits exact rotational motion vectors for mv_yaw.
static void render_road_scene(
    uint8_t *rgba, float *depth_ndc, float *mv,
    uint32_t w, uint32_t h,
    float yaw, float pitch, float fov_y,
    float near_p, float far_p,
    float plane_a, float plane_b, float char_z,
    uint32_t cx0, uint32_t cx1, uint32_t cy0, uint32_t cy1,
    float mv_yaw
) {
    const float tan_y = tanf(fov_y * 0.5f);
    const float tan_x = tan_y * ((float)w / (float)h);
    const float cy = cosf(yaw), sy = sinf(yaw);
    const float cp = cosf(pitch), sp = sinf(pitch);
    const float cym = cosf(mv_yaw), sym = sinf(mv_yaw);
    for (uint32_t y = 0; y < h; ++y) {
        const float cur_v = ((float)y + 0.5f) / (float)h;
        const float ndc_y = cur_v * 2.0f - 1.0f;
        for (uint32_t x = 0; x < w; ++x) {
            const float cur_u = ((float)x + 0.5f) / (float)w;
            const float ndc_x = cur_u * 2.0f - 1.0f;
            const float rx = ndc_x * tan_x;
            const float ry = ndc_y * tan_y;
            const float rz = 1.0f;
            const float qy = cp * ry - sp * rz;
            const float qz = sp * ry + cp * rz;
            const float dx = cy * rx + sy * qz;
            const float dy = qy;
            const float dz = -sy * rx + cy * qz;
            const bool in_char = (x >= cx0 && x < cx1 && y >= cy0 && y < cy1);
            float rgb[3];
            float z_d = far_p;
            if (in_char) {
                road_char_color(x, y, rgb);
                z_d = char_z;
            } else {
                float z_hit = 0.0f, x_hit = 0.0f;
                if (road_plane_hit(dx, dy, dz, plane_a, plane_b, &z_hit, &x_hit)) {
                    road_paint(x_hit, z_hit, rgb);
                    z_d = z_hit;
                } else {
                    road_sky_color(dy, dz, rgb);
                    z_d = far_p;
                }
            }
            const size_t p = (size_t)y * w + x;
            rgba[p * 4 + 0] = (uint8_t)lrintf(fminf(1.0f, fmaxf(0.0f, rgb[0])) * 255.0f);
            rgba[p * 4 + 1] = (uint8_t)lrintf(fminf(1.0f, fmaxf(0.0f, rgb[1])) * 255.0f);
            rgba[p * 4 + 2] = (uint8_t)lrintf(fminf(1.0f, fmaxf(0.0f, rgb[2])) * 255.0f);
            rgba[p * 4 + 3] = 255;
            if (depth_ndc) {
                depth_ndc[p] = ndc_depth_from_z(fmaxf(z_d, 1e-4f), near_p, far_p, true);
            }
            if (mv) {
                if (in_char) {
                    mv[p * 2 + 0] = 0.0f;
                    mv[p * 2 + 1] = 0.0f;
                } else {
                    const float odx = cym * rx + sym * rz;
                    const float ody = ry;
                    const float odz = -sym * rx + cym * rz;
                    const float old_u = ((odx / fmaxf(odz, 1e-4f)) / tan_x) * 0.5f + 0.5f;
                    const float old_v = ((ody / fmaxf(odz, 1e-4f)) / tan_y) * 0.5f + 0.5f;
                    mv[p * 2 + 0] = (old_u - cur_u) * (float)w;
                    mv[p * 2 + 1] = (old_v - cur_v) * (float)h;
                }
            }
        }
    }
}


// --- v1.2 Test 18 high-speed driving scene helpers ---
static const float DRV_TRAFFIC_Z = 3.0f;
static const float DRV_TRAFFIC_X0 = 1.05f;
static const float DRV_TRAFFIC_X1 = 2.85f;
static const float DRV_TRAFFIC_H = 1.32f;

static bool driving_road_hit(
    float dx, float dy, float dz, float a, float b,
    float *out_z, float *out_x
) {
    const float denom = dy - b * dz;
    if (!(denom > 1e-4f)) return false;
    const float s = a / denom;
    if (!(s > 0.0f)) return false;
    const float z = s * dz;
    if (!(z >= 0.5f && z <= 35.0f)) return false;
    if (out_z) *out_z = z;
    if (out_x) *out_x = s * dx;
    return true;
}

static bool driving_traffic_box(
    float dx, float dy, float dz, float plane_a, float plane_b,
    float *out_x, float *out_y
) {
    if (!(fabsf(dz) > 1e-4f)) return false;
    const float s = DRV_TRAFFIC_Z / dz;
    const float tx = s * dx;
    const float ty = s * dy;
    const float road_y = plane_a + plane_b * DRV_TRAFFIC_Z;
    if (tx < DRV_TRAFFIC_X0 || tx > DRV_TRAFFIC_X1) return false;
    if (ty < road_y - DRV_TRAFFIC_H || ty > road_y - 0.03f) return false;
    if (out_x) *out_x = tx;
    if (out_y) *out_y = ty;
    return true;
}

static void driving_traffic_color(float x, float y, float rgb[3]) {
    // Bright oncoming vehicle body (teal/amber bands, never red) so a frozen
    // depth-only sample mismatches strongly against the rotated ground truth.
    const float stripes = 0.5f + 0.5f * sinf(x * 18.0f + y * 26.0f);
    const float panel = 0.5f + 0.5f * cosf(x * 7.0f - y * 9.0f + 0.4f);
    rgb[0] = 0.10f + 0.25f * panel;
    rgb[1] = 0.45f + 0.42f * stripes;
    rgb[2] = 0.55f + 0.38f * (1.0f - stripes);
}

// Render the Test 18 driving scene: sloped road (z = 1.8 .. 35 m) with bright
// lane markings, an oncoming traffic vehicle at z = 3.0 m on the right, and a
// screen-anchored player vehicle in the lower-centre foreground at player_z.
static void render_driving_scene(
    uint8_t *rgba, float *depth_ndc, float *mv,
    uint32_t w, uint32_t h,
    float yaw, float fov_y, float near_p, float far_p,
    float plane_a, float plane_b,
    uint32_t cx0, uint32_t cx1, uint32_t cy0, uint32_t cy1,
    float player_z
) {
    const float tan_y = tanf(fov_y * 0.5f);
    const float tan_x = tan_y * ((float)w / (float)h);
    const float cy = cosf(yaw), sy = sinf(yaw);
    for (uint32_t y = 0; y < h; ++y) {
        const float ndc_y = (((float)y + 0.5f) / (float)h) * 2.0f - 1.0f;
        for (uint32_t x = 0; x < w; ++x) {
            const float ndc_x = (((float)x + 0.5f) / (float)w) * 2.0f - 1.0f;
            const float rx = ndc_x * tan_x;
            const float ry = ndc_y * tan_y;
            const float dx = cy * rx + sy;
            const float dy = ry;
            const float dz = -sy * rx + cy;
            const bool in_player = (x >= cx0 && x < cx1 && y >= cy0 && y < cy1);
            float rgb[3];
            float z_d = far_p;
            bool traffic = false;
            float z_hit = 0.0f, x_hit = 0.0f;
            const bool road_hit = driving_road_hit(
                dx, dy, dz, plane_a, plane_b, &z_hit, &x_hit);
            if (road_hit) {
                road_paint(x_hit, z_hit, rgb);
                z_d = z_hit;
            } else {
                road_sky_color(dy, dz, rgb);
                z_d = far_p;
            }
            float tx = 0.0f, ty = 0.0f;
            if (driving_traffic_box(dx, dy, dz, plane_a, plane_b, &tx, &ty)) {
                if (!road_hit || z_hit > DRV_TRAFFIC_Z) {
                    driving_traffic_color(tx, ty, rgb);
                    z_d = DRV_TRAFFIC_Z;
                    traffic = true;
                }
            }
            if (in_player) {
                road_char_color(x, y, rgb);
                z_d = player_z;
            }
            const size_t p = (size_t)y * w + x;
            rgba[p * 4 + 0] = (uint8_t)lrintf(fminf(1.0f, fmaxf(0.0f, rgb[0])) * 255.0f);
            rgba[p * 4 + 1] = (uint8_t)lrintf(fminf(1.0f, fmaxf(0.0f, rgb[1])) * 255.0f);
            rgba[p * 4 + 2] = (uint8_t)lrintf(fminf(1.0f, fmaxf(0.0f, rgb[2])) * 255.0f);
            rgba[p * 4 + 3] = 255;
            if (depth_ndc) {
                depth_ndc[p] = ndc_depth_from_z(fmaxf(z_d, 1e-4f), near_p, far_p, true);
            }
            if (mv) {
                float mvx = 0.0f, mvy = 0.0f;
                if (!in_player) {
                    if (traffic) {
                        mvx = -70.0f; // oncoming traffic, fast horizontal crossing
                    } else if (road_hit) {
                        mvy = 45.0f;  // road rushing past camera
                    }
                }
                mv[p * 2 + 0] = mvx;
                mv[p * 2 + 1] = mvy;
            }
        }
    }
}

// Near-band PSNR over the sloped road (1.8 m <= z <= 4.0 m) and oncoming
// traffic vehicle (z = 3.0 m), excluding the screen-anchored player vehicle
// and a 48 px feather/disocclusion margin around it.
static bool driving_near_sample(
    float dx, float dy, float dz, float plane_a, float plane_b
) {
    float z_hit = 0.0f, x_hit = 0.0f;
    if (driving_road_hit(dx, dy, dz, plane_a, plane_b, &z_hit, &x_hit)) {
        if (z_hit >= 1.8f && z_hit <= 4.0f) return true;
    }
    return driving_traffic_box(dx, dy, dz, plane_a, plane_b, NULL, NULL);
}

static double driving_near_band_psnr(
    const uint8_t *out, const uint8_t *gt,
    uint32_t w, uint32_t h,
    float yaw, float fov_y, float plane_a, float plane_b,
    uint32_t cx0, uint32_t cx1, uint32_t cy0, uint32_t cy1,
    size_t *out_samples
) {
    const float tan_y = tanf(fov_y * 0.5f);
    const float tan_x = tan_y * ((float)w / (float)h);
    const float cy = cosf(yaw), sy = sinf(yaw);
    double mse = 0.0;
    size_t n = 0;
    const int margin = 48;
    const int border = 96;
    for (uint32_t y = (uint32_t)border; y < h - (uint32_t)border; ++y) {
        const float ndc_y = (((float)y + 0.5f) / (float)h) * 2.0f - 1.0f;
        for (uint32_t x = (uint32_t)border; x < w - (uint32_t)border; ++x) {
            const int xi = (int)x, yi = (int)y;
            if (xi >= (int)cx0 - margin && xi <= (int)cx1 + margin &&
                yi >= (int)cy0 - margin && yi <= (int)cy1 + margin) {
                continue;
            }
            const float ndc_x = (((float)x + 0.5f) / (float)w) * 2.0f - 1.0f;
            const float rx = ndc_x * tan_x;
            const float ry = ndc_y * tan_y;
            const float dx = cy * rx + sy;
            const float dy = ry;
            const float dz = -sy * rx + cy;
            // Exclude a small silhouette margin around the oncoming vehicle
            // (bilinear edge anti-aliasing vs analytic GT, same convention as
            // the 48 px player-vehicle margin above).
            if (fabsf(dz) > 1e-4f) {
                const float s_t = DRV_TRAFFIC_Z / dz;
                const float tx = s_t * dx;
                const float ty = s_t * dy;
                const float road_y = plane_a + plane_b * DRV_TRAFFIC_Z;
                const float y0 = road_y - DRV_TRAFFIC_H;
                const float y1 = road_y - 0.03f;
                const float m = 0.015f;
                const bool near_box =
                    tx > DRV_TRAFFIC_X0 - m && tx < DRV_TRAFFIC_X1 + m &&
                    ty > y0 - m && ty < y1 + m;
                const bool core_box =
                    tx > DRV_TRAFFIC_X0 + m && tx < DRV_TRAFFIC_X1 - m &&
                    ty > y0 + m && ty < y1 - m;
                if (near_box && !core_box) continue;
            }
            if (!driving_near_sample(dx, dy, dz, plane_a, plane_b)) continue;
            const size_t idx = (size_t)y * w + x;
            for (int c = 0; c < 3; ++c) {
                const double d = (double)out[idx * 4 + c] - (double)gt[idx * 4 + c];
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

// PSNR over the road/ground transition band z in [2 m, 6 m] outside the
// screen-anchored character (and its 48 px disocclusion/feather margin).
static double road_band_psnr(
    const uint8_t *out, const uint8_t *gt,
    uint32_t w, uint32_t h,
    float yaw, float fov_y,
    float plane_a, float plane_b,
    uint32_t cx0, uint32_t cx1, uint32_t cy0, uint32_t cy1,
    size_t *out_samples
) {
    const float tan_y = tanf(fov_y * 0.5f);
    const float tan_x = tan_y * ((float)w / (float)h);
    const float cy = cosf(yaw), sy = sinf(yaw);
    double mse = 0.0;
    size_t n = 0;
    const int margin_px = 48;
    for (uint32_t y = 48; y < h - 48; ++y) {
        const float ndc_y = (((float)y + 0.5f) / (float)h) * 2.0f - 1.0f;
        for (uint32_t x = 48; x < w - 48; ++x) {
            const int xi = (int)x, yi = (int)y;
            if (xi >= (int)cx0 - margin_px && xi <= (int)cx1 + margin_px &&
                yi >= (int)cy0 - margin_px && yi <= (int)cy1 + margin_px) {
                continue;
            }
            const float ndc_x = (((float)x + 0.5f) / (float)w) * 2.0f - 1.0f;
            const float rx = ndc_x * tan_x;
            const float ry = ndc_y * tan_y;
            const float dx = cy * rx + sy;
            const float dy = ry;
            const float dz = -sy * rx + cy;
            float z_band = 0.0f;
            if (!road_plane_hit(dx, dy, dz, plane_a, plane_b, &z_band, NULL)) continue;
            if (!(z_band >= 2.0f && z_band <= 6.0f)) continue;
            const size_t idx = (size_t)y * w + x;
            for (int c = 0; c < 3; ++c) {
                const double d = (double)out[idx * 4 + c] - (double)gt[idx * 4 + c];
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

static bool run_mode_trial(
    id<MTLDevice> device,
    id<MTLCommandQueue> queue,
    id<MTLTexture> tex_in,
    id<MTLTexture> tex_out,
    const MetalReflexWarpParams *wp,
    MetalReflexMode mode,
    int frames,
    int passes,
    MetalReflexStats *out_stats
) {
    MetalReflexConfig mcfg = {
        .max_frames_in_flight = (mode == METAL_REFLEX_MODE_OFF) ? 3u : 2u,
        .safety_margin_ms = 1.25,
        .ema_alpha = 0.25,
        .enable_frame_warp = true,
        .target_fps = 0.0,
    };
    MetalReflexContext *mctx = metal_reflex_create((__bridge void *)device, &mcfg);
    if (!mctx) return false;
    metal_reflex_set_mode(mctx, mode);

    for (int phase = 0; phase < 2; ++phase) {
        const int count = (phase == 0) ? 6 : frames;
        id<MTLCommandBuffer> ring[3] = {nil, nil, nil};
        id<MTLCommandBuffer> submitted[64] = {nil};
        int ring_slot = 0;
        if (count > 64) return false;
        for (int f = 0; f < count; ++f) {
            if (mode == METAL_REFLEX_MODE_OFF && ring[ring_slot]) {
                [ring[ring_slot] waitUntilCompleted];
            }
            metal_reflex_sleep(mctx);
            metal_reflex_mark_sim_start(mctx);
            spin_ms(0.35);
            id<MTLCommandBuffer> fcb = [queue commandBuffer];
            for (int p = 0; p < passes; ++p) {
                if (!metal_reflex_encode_frame_warp(mctx, (__bridge void *)fcb,
                        (__bridge void *)tex_in, (__bridge void *)tex_out, wp)) {
                    metal_reflex_destroy(mctx);
                    return false;
                }
            }
            metal_reflex_mark_sim_end(mctx);
            metal_reflex_attach_command_buffer(mctx, (__bridge void *)fcb);
            [fcb commit];
            submitted[f] = fcb;
            if (mode == METAL_REFLEX_MODE_OFF) {
                ring[ring_slot] = fcb;
                ring_slot = (ring_slot + 1) % 3;
            }
        }
        for (int f = 0; f < count; ++f) {
            if (submitted[f]) [submitted[f] waitUntilCompleted];
        }
        if (phase == 0) {
            metal_reflex_reset_latency_stats(mctx);
        }
    }
    metal_reflex_get_stats(mctx, out_stats);
    metal_reflex_destroy(mctx);
    return true;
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

        // Warm up the pipeline, then take the median of GPU-timed dispatches so
        // occasional OS/GPU DVFS outliers don't skew the measurement.
        {
            for (int w = 0; w < 3; ++w) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (!metal_reflex_encode_frame_warp(ctx, (__bridge void *)cb, (__bridge void *)tex_in,
                                                    (__bridge void *)tex_out, &wp)) {
                    fprintf(stderr, "Warmup warp encode failed\n");
                    return 3;
                }
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
        double warp_samples[11];
        const int WARP_TIMING_ITERS = 11;
        for (int i = 0; i < WARP_TIMING_ITERS; ++i) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!metal_reflex_encode_frame_warp(ctx, (__bridge void *)cb, (__bridge void *)tex_in,
                                                (__bridge void *)tex_out, &wp)) {
                fprintf(stderr, "Warp encode failed\n");
                return 3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            warp_samples[i] = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        double warp_gpu_avg_ms = median_double(warp_samples, WARP_TIMING_ITERS);
        double warp_gpu_max = warp_samples[WARP_TIMING_ITERS - 1];

        [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
        double warp_psnr = interior_psnr(out_cpu, gt_cpu, W, H);
        double unwarped_psnr = interior_psnr(old_cpu, gt_cpu, W, H);
        printf("  [Reflex 2 Rotational Warp @ 1080p] gpu_avg=%.3f ms (max=%.3f ms) | unwarped_PSNR=%.2f dB -> warped_PSNR=%.2f dB (+%.2f dB)\n",
               warp_gpu_avg_ms, warp_gpu_max, unwarped_psnr, warp_psnr, warp_psnr - unwarped_psnr);
        if (warp_psnr < 50.0) {
            fprintf(stderr, "FAIL: rotational warp PSNR too low (%.2f dB, need >= 50 dB)\n", warp_psnr);
            return 4;
        }
        const double warp_gpu_limit = getenv("REFLEX_SHARED_GPU") ? 0.65 : 0.25;
        if (warp_gpu_avg_ms >= warp_gpu_limit) {
            fprintf(stderr, "FAIL: warp GPU time too high (%.3f ms, need < %.2f ms)\n", warp_gpu_avg_ms, warp_gpu_limit);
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
        double depth_samples[11];
        const int DEPTH_TIMING_ITERS = 11;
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
            depth_samples[i] = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        double depth_gpu_avg_ms = median_double(depth_samples, DEPTH_TIMING_ITERS);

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

        // --- Test 5: Mode selection + OFF/ON/ON_PLUS_BOOST/ULTRA_LOW_LATENCY percentiles ---
        MetalReflexMode default_mode = metal_reflex_get_mode(ctx);
        metal_reflex_set_mode(ctx, METAL_REFLEX_MODE_ON_PLUS_BOOST);
        MetalReflexMode boost_mode = metal_reflex_get_mode(ctx);
        metal_reflex_set_mode(ctx, METAL_REFLEX_MODE_OFF);
        MetalReflexMode off_mode = metal_reflex_get_mode(ctx);
        metal_reflex_set_mode(ctx, METAL_REFLEX_MODE_ULTRA_LOW_LATENCY);
        MetalReflexMode ultra_mode = metal_reflex_get_mode(ctx);
        metal_reflex_set_mode(ctx, METAL_REFLEX_MODE_ON);
        if (default_mode != METAL_REFLEX_MODE_ON ||
            boost_mode != METAL_REFLEX_MODE_ON_PLUS_BOOST ||
            off_mode != METAL_REFLEX_MODE_OFF ||
            ultra_mode != METAL_REFLEX_MODE_ULTRA_LOW_LATENCY ||
            metal_reflex_get_mode(ctx) != METAL_REFLEX_MODE_ON) {
            fprintf(stderr, "FAIL: mode get/set mismatch\n");
            return 8;
        }

        MetalReflexStats mode_stats[4];
        const MetalReflexMode modes[4] = {
            METAL_REFLEX_MODE_OFF, METAL_REFLEX_MODE_ON,
            METAL_REFLEX_MODE_ON_PLUS_BOOST, METAL_REFLEX_MODE_ULTRA_LOW_LATENCY
        };
        const char *mode_names[4] = {
            "OFF", "ON", "ON_PLUS_BOOST", "ULTRA_LOW_LATENCY"
        };
        const int MODE_FRAMES = 40;
        const int MODE_PASSES = 80;
        for (int mi = 0; mi < 4; ++mi) {
            if (!run_mode_trial(device, queue, tex_in, tex_out, &wp, modes[mi],
                                MODE_FRAMES, MODE_PASSES, &mode_stats[mi])) {
                fprintf(stderr, "FAIL: mode trial failed\n");
                return 8;
            }
            printf("  [Reflex 1 Mode %-14s] p50=%.3f ms p95=%.3f ms p99=%.3f ms min=%.3f ms (frames=%d | ema_gpu=%.3f p90_gpu=%.3f ema_cpu=%.3f)\n",
                   mode_names[mi],
                   mode_stats[mi].p50_latency_ms, mode_stats[mi].p95_latency_ms,
                   mode_stats[mi].p99_latency_ms, mode_stats[mi].min_latency_ms,
                   MODE_FRAMES, mode_stats[mi].ema_gpu_ms, mode_stats[mi].p90_gpu_ms,
                   mode_stats[mi].ema_cpu_sim_ms);
            if (!(mode_stats[mi].p50_latency_ms > 0.0) ||
                !(mode_stats[mi].p95_latency_ms >= mode_stats[mi].p50_latency_ms) ||
                !(mode_stats[mi].p99_latency_ms >= mode_stats[mi].p95_latency_ms) ||
                !(mode_stats[mi].min_latency_ms > 0.0) ||
                mode_stats[mi].min_latency_ms > mode_stats[mi].p50_latency_ms + 1e-6) {
                fprintf(stderr, "FAIL: latency percentiles invalid for mode %s\n", mode_names[mi]);
                return 8;
            }
        }
        if (!(mode_stats[1].p50_latency_ms < mode_stats[0].p50_latency_ms)) {
            fprintf(stderr, "FAIL: ON latency (%.3f ms) not below OFF (%.3f ms)\n",
                    mode_stats[1].p50_latency_ms, mode_stats[0].p50_latency_ms);
            return 8;
        }
        if (!(mode_stats[2].p50_latency_ms <= mode_stats[1].p50_latency_ms + 0.20)) {
            fprintf(stderr, "FAIL: ON_PLUS_BOOST latency (%.3f ms) not <= ON (%.3f ms)\n",
                    mode_stats[2].p50_latency_ms, mode_stats[1].p50_latency_ms);
            return 8;
        }
        if (!(mode_stats[3].p50_latency_ms <= mode_stats[1].p50_latency_ms + 0.50)) {
            fprintf(stderr, "FAIL: ULTRA_LOW_LATENCY latency (%.3f ms) not near/below ON (%.3f ms)\n",
                    mode_stats[3].p50_latency_ms, mode_stats[1].p50_latency_ms);
            return 8;
        }
        printf("  [Reflex 1 Mode Summary] OFF->ON saved p50=%.3f ms p95=%.3f ms p99=%.3f ms | ON->BOOST p50 delta=%.3f ms | ON->ULTRA p50 delta=%.3f ms\n",
               mode_stats[0].p50_latency_ms - mode_stats[1].p50_latency_ms,
               mode_stats[0].p95_latency_ms - mode_stats[1].p95_latency_ms,
               mode_stats[0].p99_latency_ms - mode_stats[1].p99_latency_ms,
               mode_stats[1].p50_latency_ms - mode_stats[2].p50_latency_ms,
               mode_stats[1].p50_latency_ms - mode_stats[3].p50_latency_ms);

        // --- Test 6: MFG residual warp helper (unit + GPU warp) ---
        {
            MetalReflexMfgWarpInput mi;
            memset(&mi, 0, sizeof(mi));
            mi.width = W; mi.height = H;
            mi.fov_y_rad = fov_y; mi.aspect = (float)W / (float)H;
            mi.interpolation_t = 0.5f;
            mi.delta_yaw_rad = 0.06f;
            mi.delta_pitch_rad = -0.02f;
            mi.delta_pos[0] = 0.20f; mi.delta_pos[1] = -0.10f; mi.delta_pos[2] = 0.08f;
            mi.near_plane = 0.1f; mi.far_plane = 100.0f;
            mi.depth_reversed_z = true; mi.has_depth = true;
            MetalReflexWarpParams mparam;
            if (!metal_reflex_compute_mfg_residual_warp(&mi, &mparam)) {
                fprintf(stderr, "FAIL: mfg residual helper rejected valid input\n");
                return 9;
            }
            if (fabsf(mparam.delta_yaw_rad - 0.03f) > 1e-6f ||
                fabsf(mparam.delta_pitch_rad + 0.01f) > 1e-6f ||
                fabsf(mparam.delta_pos[0] - 0.10f) > 1e-6f ||
                fabsf(mparam.delta_pos[1] + 0.05f) > 1e-6f ||
                fabsf(mparam.delta_pos[2] - 0.04f) > 1e-6f ||
                !mparam.depth_reversed_z || mparam.near_plane != 0.1f ||
                mparam.far_plane != 100.0f) {
                fprintf(stderr, "FAIL: mfg residual half-t mismatch\n");
                return 9;
            }
            // Angular velocity * time overrides delta.
            MetalReflexMfgWarpInput mv = mi;
            mv.interpolation_t = 0.25f;
            mv.angular_vel_yaw_rad_s = 1.2f;
            mv.angular_vel_pitch_rad_s = -0.4f;
            mv.time_since_last_real_frame_s = 0.1f;
            if (!metal_reflex_compute_mfg_residual_warp(&mv, &mparam)) {
                fprintf(stderr, "FAIL: mfg velocity input rejected\n");
                return 9;
            }
            if (fabsf(mparam.delta_yaw_rad - 0.09f) > 1e-5f ||
                fabsf(mparam.delta_pitch_rad + 0.03f) > 1e-5f ||
                fabsf(mparam.delta_pos[0] - 0.15f) > 1e-5f) {
                fprintf(stderr, "FAIL: mfg velocity residual mismatch (yaw=%.5f pitch=%.5f)\n",
                        mparam.delta_yaw_rad, mparam.delta_pitch_rad);
                return 9;
            }
            MetalReflexMfgWarpInput bad = mi;
            if (metal_reflex_compute_mfg_residual_warp(NULL, &mparam) ||
                metal_reflex_compute_mfg_residual_warp(&mi, NULL)) {
                fprintf(stderr, "FAIL: mfg helper accepted NULL\n");
                return 9;
            }
            bad.width = 0;
            if (metal_reflex_compute_mfg_residual_warp(&bad, &mparam)) {
                fprintf(stderr, "FAIL: mfg helper accepted width=0\n");
                return 9;
            }
            bad = mi;
            bad.near_plane = 50.0f; bad.far_plane = 10.0f;
            if (metal_reflex_compute_mfg_residual_warp(&bad, &mparam)) {
                fprintf(stderr, "FAIL: mfg helper accepted inverted depth planes\n");
                return 9;
            }

            // GPU: generated frame at t * delta warped by residual -> final delta pose.
            const float mfg_yaw_total = 4.0f * (float)M_PI / 180.0f;
            const float mfg_pitch_total = -1.5f * (float)M_PI / 180.0f;
            const float t = 0.5f;
            render_panorama(old_cpu, W, H, t * mfg_yaw_total, t * mfg_pitch_total, fov_y);
            render_panorama(gt_cpu, W, H, mfg_yaw_total, mfg_pitch_total, fov_y);
            [tex_in replaceRegion:region mipmapLevel:0 withBytes:old_cpu bytesPerRow:W * 4];
            MetalReflexMfgWarpInput gi = mi;
            gi.interpolation_t = t;
            gi.delta_yaw_rad = mfg_yaw_total;
            gi.delta_pitch_rad = mfg_pitch_total;
            memset(gi.delta_pos, 0, sizeof(gi.delta_pos));
            gi.has_depth = false;
            MetalReflexWarpParams gp;
            if (!metal_reflex_compute_mfg_residual_warp(&gi, &gp)) {
                fprintf(stderr, "FAIL: mfg GPU params failed\n");
                return 9;
            }
            id<MTLCommandBuffer> mcb = [queue commandBuffer];
            if (!metal_reflex_encode_frame_warp(ctx, (__bridge void *)mcb,
                    (__bridge void *)tex_in, (__bridge void *)tex_out, &gp)) {
                fprintf(stderr, "FAIL: mfg warp encode failed\n");
                return 9;
            }
            [mcb commit];
            [mcb waitUntilCompleted];
            [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
            double mfg_psnr = interior_psnr(out_cpu, gt_cpu, W, H);
            double mfg_unwarped = interior_psnr(old_cpu, gt_cpu, W, H);
            printf("  [Reflex 2 MFG Residual Warp @ t=%.2f] unwarped_PSNR=%.2f dB -> warped_PSNR=%.2f dB (+%.2f dB)\n",
                   t, mfg_unwarped, mfg_psnr, mfg_psnr - mfg_unwarped);
            if (mfg_psnr < 50.0) {
                fprintf(stderr, "FAIL: MFG residual warp PSNR too low (%.2f dB)\n", mfg_psnr);
                return 9;
            }
        }

        // --- Test 7: Foreground-protected 3D warp (fast turn + parallax disocclusion) ---
        {
            uint8_t *fg_old = malloc((size_t)W * H * 4);
            uint8_t *fg_gt = malloc((size_t)W * H * 4);
            float *fg_depth = malloc((size_t)W * H * sizeof(float));
            float *gt_depth = malloc((size_t)W * H * sizeof(float));
            const float fg_yaw = 3.0f * (float)M_PI / 180.0f;
            const float fg_pitch = -1.0f * (float)M_PI / 180.0f;
            const float fg_pos[3] = { 0.010f, -0.004f, 0.002f };
            const float zero_pos[3] = { 0.0f, 0.0f, 0.0f };
            render_fg_scene(fg_old, fg_depth, W, H, 0.0f, 0.0f, zero_pos, fov_y,
                            near_plane, far_plane);
            render_fg_scene(fg_gt, gt_depth, W, H, fg_yaw, fg_pitch, fg_pos, fov_y,
                            near_plane, far_plane);
            [tex_in replaceRegion:region mipmapLevel:0 withBytes:fg_old bytesPerRow:W * 4];
            [tex_depth replaceRegion:region mipmapLevel:0 withBytes:fg_depth bytesPerRow:W * 4];
            MetalReflexWarpParams fwp = {
                .width = W, .height = H,
                .delta_yaw_rad = fg_yaw,
                .delta_pitch_rad = fg_pitch,
                .fov_y_rad = fov_y,
                .aspect = (float)W / (float)H,
                .delta_pos = { fg_pos[0], fg_pos[1], fg_pos[2] },
                .depth_reversed_z = true,
                .near_plane = near_plane,
                .far_plane = far_plane,
            };
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (!metal_reflex_encode_frame_warp_ex(ctx, (__bridge void *)cb,
                        (__bridge void *)tex_in, (__bridge void *)tex_depth, NULL,
                        (__bridge void *)tex_out, &fwp)) {
                    fprintf(stderr, "FAIL: fg warp encode failed\n");
                    return 10;
                }
                [cb commit];
                [cb waitUntilCompleted];
            }
            double fg_samples[11];
            for (int i = 0; i < 11; ++i) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                metal_reflex_encode_frame_warp_ex(ctx, (__bridge void *)cb,
                    (__bridge void *)tex_in, (__bridge void *)tex_depth, NULL,
                    (__bridge void *)tex_out, &fwp);
                [cb commit];
                [cb waitUntilCompleted];
                fg_samples[i] = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
            double fg_gpu_avg = median_double(fg_samples, 11);
            [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];

            size_t fg_bg_pixels = 0, fg_leaks = 0;
            double mse_fg = 0.0, mse_fg_interior = 0.0, mse_bg_silhouette = 0.0;
            size_t n_fg = 0, n_fg_interior = 0, n_sil = 0;
            const float depth_mid = 0.5f * (ndc_depth_from_z(4.0f, near_plane, far_plane, true) +
                                            ndc_depth_from_z(10.0f, near_plane, far_plane, true));
            for (uint32_t y = 8; y < H - 8; ++y) {
                for (uint32_t x = 8; x < W - 8; ++x) {
                    size_t i = ((size_t)y * W + x);
                    size_t idx = i * 4;
                    double r = out_cpu[idx + 0] / 255.0;
                    double g = out_cpu[idx + 1] / 255.0;
                    double b = out_cpu[idx + 2] / 255.0;
                    const bool gt_bg = (gt_depth[i] < depth_mid);
                    if (gt_bg) {
                        fg_bg_pixels++;
                        // A broad foreground smear would colour thousands of
                        // background pixels; only single-texel silhouette
                        // quantization pixels are tolerated.
                        if (r > 0.72 && g < 0.22 && b < 0.22) fg_leaks++;
                    } else {
                        n_fg++;
                        for (int c = 0; c < 3; ++c) {
                            double d = (double)out_cpu[idx + c] - (double)fg_gt[idx + c];
                            mse_fg += d * d;
                        }
                        bool interior = true;
                        for (int oy = -2; oy <= 2 && interior; ++oy) {
                            for (int ox = -2; ox <= 2; ++ox) {
                                if (gt_depth[(size_t)(y + oy) * W + (x + ox)] < depth_mid) {
                                    interior = false;
                                    break;
                                }
                            }
                        }
                        if (interior) {
                            n_fg_interior++;
                            for (int c = 0; c < 3; ++c) {
                                double d = (double)out_cpu[idx + c] - (double)fg_gt[idx + c];
                                mse_fg_interior += d * d;
                            }
                        }
                    }
                    // Background pixels that were occluded by the foreground in
                    // the old frame (newly exposed parallax disocclusion).
                    if (gt_bg && fg_depth[i] >= depth_mid) {
                        for (int c = 0; c < 3; ++c) {
                            double d = (double)out_cpu[idx + c] - (double)fg_gt[idx + c];
                            mse_bg_silhouette += d * d; n_sil++;
                        }
                    }
                }
            }
            double fg_psnr = n_fg ? 10.0 * log10((255.0 * 255.0) / (mse_fg / (double)n_fg)) : 99.0;
            double fg_int_mse = n_fg_interior ? mse_fg_interior / (double)n_fg_interior : 0.0;
            double fg_int_psnr = fg_int_mse < 1e-9
                ? 99.0 : 10.0 * log10((255.0 * 255.0) / fg_int_mse);
            double sil_psnr = n_sil ? 10.0 * log10((255.0 * 255.0) / (mse_bg_silhouette / (double)n_sil)) : 99.0;
            printf("  [Reflex 2 Foreground-Protected Warp @ 1080p] gpu_avg=%.3f ms | bg_pixels=%zu fg_colour_leaks=%zu | fg_interior_PSNR=%.2f dB (full %.2f dB) | disoccluded_bg_samples=%zu sil_PSNR=%.2f dB\n",
                   fg_gpu_avg, fg_bg_pixels, fg_leaks, fg_int_psnr, fg_psnr, n_sil, sil_psnr);
            if (fg_gpu_avg >= warp_gpu_limit) {
                fprintf(stderr, "FAIL: fg warp GPU time too high (%.3f ms)\n", fg_gpu_avg);
                return 10;
            }
            if (fg_leaks > 64 || fg_leaks * 10000 > fg_bg_pixels) {
                fprintf(stderr, "FAIL: foreground colour smeared into %zu background pixels\n",
                        fg_leaks);
                return 10;
            }
            if (fg_int_psnr < 50.0) {
                fprintf(stderr, "FAIL: foreground interior PSNR too low (%.2f dB)\n", fg_int_psnr);
                return 10;
            }
            if (sil_psnr < 25.0) {
                fprintf(stderr, "FAIL: disoccluded background PSNR too low (%.2f dB)\n", sil_psnr);
                return 10;
            }
            free(fg_old); free(fg_gt); free(fg_depth); free(gt_depth);
        }

        // --- Test 8: MFG + Reflex 2 combined 30 FPS -> 120 FPS (x4) cadence ---
        {
            enum { CADENCE_CYCLES = 7 };
            const float ts[3] = { 0.25f, 0.50f, 0.75f };
            const double target_real_fps = 30.0;
            const double real_period_ms = 1000.0 / target_real_fps;
            const double present_period_ms = real_period_ms / 4.0; // 120 Hz present cadence

            MetalReflexConfig cad_cfg = {
                .max_frames_in_flight = 1,
                .safety_margin_ms = 0.5,
                .ema_alpha = 0.25,
                .enable_frame_warp = true,
                .target_fps = target_real_fps,
            };
            MetalReflexContext *cad_ctx =
                metal_reflex_create((__bridge void *)device, &cad_cfg);
            if (!cad_ctx) {
                fprintf(stderr, "FAIL: failed to create cadence context\n");
                return 11;
            }

            uint8_t *gen_cpu[3] = { NULL, NULL, NULL };
            float *gen_depth_cpu[3] = { NULL, NULL, NULL };
            id<MTLTexture> tex_gen[3] = { nil, nil, nil };
            id<MTLTexture> tex_gen_depth[3] = { nil, nil, nil };
            MetalReflexWarpParams residual_params[3];
            for (int j = 0; j < 3; ++j) {
                gen_cpu[j] = malloc((size_t)W * H * 4);
                gen_depth_cpu[j] = malloc((size_t)W * H * sizeof(float));
                if (!gen_cpu[j] || !gen_depth_cpu[j]) {
                    fprintf(stderr, "FAIL: generated frame allocation\n");
                    return 11;
                }
                float tpos[3] = {
                    ts[j] * delta_pos[0], ts[j] * delta_pos[1], ts[j] * delta_pos[2]
                };
                render_plane_view_ex(gen_cpu[j], gen_depth_cpu[j], W, H,
                                     ts[j] * dyaw, ts[j] * dpitch, tpos,
                                     plane_z, fov_y, near_plane, far_plane, true);
                tex_gen[j] = [device newTextureWithDescriptor:desc];
                tex_gen_depth[j] = [device newTextureWithDescriptor:depth_desc];
                if (!tex_gen[j] || !tex_gen_depth[j]) {
                    fprintf(stderr, "FAIL: generated frame texture\n");
                    return 11;
                }
                [tex_gen[j] replaceRegion:region mipmapLevel:0
                                withBytes:gen_cpu[j] bytesPerRow:W * 4];
                [tex_gen_depth[j] replaceRegion:region mipmapLevel:0
                                      withBytes:gen_depth_cpu[j] bytesPerRow:W * 4];

                MetalReflexMfgWarpInput mi;
                memset(&mi, 0, sizeof(mi));
                mi.width = W;
                mi.height = H;
                mi.fov_y_rad = fov_y;
                mi.aspect = (float)W / (float)H;
                mi.interpolation_t = ts[j];
                mi.delta_yaw_rad = dyaw;
                mi.delta_pitch_rad = dpitch;
                mi.delta_pos[0] = delta_pos[0];
                mi.delta_pos[1] = delta_pos[1];
                mi.delta_pos[2] = delta_pos[2];
                mi.near_plane = near_plane;
                mi.far_plane = far_plane;
                mi.depth_reversed_z = true;
                mi.has_depth = true;
                if (!metal_reflex_compute_mfg_residual_warp(&mi, &residual_params[j])) {
                    fprintf(stderr, "FAIL: cadence residual params rejected t=%.2f\n", ts[j]);
                    return 11;
                }
            }

            // Precompute opaque HUD pixel indices for fast per-frame bit-exact checks.
            size_t *ui_indices = malloc((size_t)W * H * sizeof(size_t));
            if (!ui_indices) {
                fprintf(stderr, "FAIL: UI index allocation\n");
                return 11;
            }
            size_t ui_opaque_count = 0;
            for (size_t i = 0; i < (size_t)W * H; ++i) {
                if (ui_cpu[i * 4 + 3] == 255) ui_indices[ui_opaque_count++] = i;
            }

            // Warm up the residual-warp GPU path and GPU clocks before timed cadence frames.
            {
                id<MTLCommandBuffer> wcb = [queue commandBuffer];
                for (int w = 0; w < 16; ++w) {
                    for (int j = 0; j < 3; ++j) {
                        if (!metal_reflex_encode_frame_warp_ex(cad_ctx, (__bridge void *)wcb,
                                (__bridge void *)tex_gen[j], (__bridge void *)tex_gen_depth[j],
                                (__bridge void *)tex_ui, (__bridge void *)tex_out,
                                &residual_params[j])) {
                            fprintf(stderr, "FAIL: cadence warmup encode\n");
                            return 11;
                        }
                    }
                }
                [wcb commit];
                [wcb waitUntilCompleted];
            }

            double real_intervals[CADENCE_CYCLES - 1];
            int real_interval_count = 0;
            uint64_t prev_real_t = 0;
            double warp_ms[3][CADENCE_CYCLES];
            double min_psnr_t[3] = { 99.0, 99.0, 99.0 };
            size_t cadence_ui_mismatches = 0;
            size_t cadence_warp_count = 0;

            for (int cycle = 0; cycle < CADENCE_CYCLES; ++cycle) {
                // Reflex 1 paces the real 30 FPS frame.
                metal_reflex_sleep(cad_ctx);
                uint64_t real_t = now_ns();
                if (prev_real_t > 0) {
                    real_intervals[real_interval_count++] =
                        (double)(real_t - prev_real_t) / 1e6;
                }
                prev_real_t = real_t;

                metal_reflex_mark_sim_start(cad_ctx);
                id<MTLCommandBuffer> real_cb = [queue commandBuffer];
                if (!metal_reflex_encode_frame_warp_ex(cad_ctx, (__bridge void *)real_cb,
                        (__bridge void *)tex_in, (__bridge void *)tex_depth,
                        (__bridge void *)tex_ui, (__bridge void *)tex_out, &wp_depth)) {
                    fprintf(stderr, "FAIL: cadence real frame encode\n");
                    return 11;
                }
                metal_reflex_mark_sim_end(cad_ctx);
                metal_reflex_attach_command_buffer(cad_ctx, (__bridge void *)real_cb);
                [real_cb commit];
                [real_cb waitUntilCompleted];

                // Three MFG intermediate frames complete the 30 -> 120 FPS x4 cadence.
                for (int j = 0; j < 3; ++j) {
                    uint64_t slot_t = real_t +
                        (uint64_t)((double)(j + 1) * present_period_ms * 1e6);
                    wait_until_ns(slot_t);

                    // Keep GPU clocks warm before the single timed dispatch: the
                    // 8.3 ms present slot idle gap otherwise lets headless DVFS
                    // drift the warp timing well above its true hot-clock cost.
                    {
                        id<MTLCommandBuffer> hot_cb = [queue commandBuffer];
                        for (int w = 0; w < 8; ++w) {
                            metal_reflex_encode_frame_warp_ex(cad_ctx, (__bridge void *)hot_cb,
                                (__bridge void *)tex_gen[j], (__bridge void *)tex_gen_depth[j],
                                (__bridge void *)tex_ui, (__bridge void *)tex_out,
                                &residual_params[j]);
                        }
                        [hot_cb commit];
                        [hot_cb waitUntilCompleted];
                    }

                    id<MTLCommandBuffer> mcb = [queue commandBuffer];
                    if (!metal_reflex_encode_frame_warp_ex(cad_ctx, (__bridge void *)mcb,
                            (__bridge void *)tex_gen[j], (__bridge void *)tex_gen_depth[j],
                            (__bridge void *)tex_ui, (__bridge void *)tex_out,
                            &residual_params[j])) {
                        fprintf(stderr, "FAIL: cadence MFG warp encode t=%.2f\n", ts[j]);
                        return 11;
                    }
                    [mcb commit];
                    [mcb waitUntilCompleted];
                    warp_ms[j][cycle] = (mcb.GPUEndTime - mcb.GPUStartTime) * 1000.0;
                    cadence_warp_count++;

                    [tex_out getBytes:out_cpu bytesPerRow:W * 4
                          fromRegion:region mipmapLevel:0];
                    for (size_t k = 0; k < ui_opaque_count; ++k) {
                        size_t idx = ui_indices[k] * 4;
                        if (out_cpu[idx + 0] != ui_cpu[idx + 0] ||
                            out_cpu[idx + 1] != ui_cpu[idx + 1] ||
                            out_cpu[idx + 2] != ui_cpu[idx + 2] ||
                            out_cpu[idx + 3] != ui_cpu[idx + 3]) {
                            cadence_ui_mismatches++;
                        }
                    }
                    if (cycle == 0) {
                        double psnr = interior_psnr_excluding_ui(
                            out_cpu, gt_plane, ui_cpu, W, H, NULL);
                        if (psnr < min_psnr_t[j]) min_psnr_t[j] = psnr;
                    }
                }
            }

            double interval_sum = 0.0, interval_min = 1e9, interval_max = 0.0;
            for (int i = 0; i < real_interval_count; ++i) {
                interval_sum += real_intervals[i];
                if (real_intervals[i] < interval_min) interval_min = real_intervals[i];
                if (real_intervals[i] > interval_max) interval_max = real_intervals[i];
            }
            double avg_real_interval = real_interval_count > 0
                ? interval_sum / (double)real_interval_count : 0.0;

            double median_warp_ms[3] = { 0.0, 0.0, 0.0 };
            double max_warp_ms = 0.0;
            for (int j = 0; j < 3; ++j) {
                double tmp[CADENCE_CYCLES];
                for (int c = 0; c < CADENCE_CYCLES; ++c) {
                    tmp[c] = warp_ms[j][c];
                    if (warp_ms[j][c] > max_warp_ms) max_warp_ms = warp_ms[j][c];
                }
                median_warp_ms[j] = median_double(tmp, CADENCE_CYCLES);
            }
            MetalReflexStats cad_st;
            metal_reflex_get_stats(cad_ctx, &cad_st);
            printf("  [MFG+Reflex2 Cadence 30->120 FPS x4] real_interval_avg=%.2f ms (target %.2f ms, min=%.2f max=%.2f ms) | warps=%zu | UI opaque_px=%zu mismatches=%zu | GPU/warp t=0.25:%.3f ms t=0.50:%.3f ms t=0.75:%.3f ms (max=%.3f ms) | PSNR t=0.25:%.2f t=0.50:%.2f t=0.75:%.2f dB | paced=%llu\n",
                   avg_real_interval, real_period_ms, interval_min, interval_max,
                   cadence_warp_count, ui_opaque_count, cadence_ui_mismatches,
                   median_warp_ms[0], median_warp_ms[1], median_warp_ms[2], max_warp_ms,
                   min_psnr_t[0], min_psnr_t[1], min_psnr_t[2],
                   (unsigned long long)cad_st.frames_paced);

            if (!(avg_real_interval >= real_period_ms * 0.95 &&
                  avg_real_interval <= real_period_ms * 1.5 &&
                  interval_min >= real_period_ms * 0.85)) {
                fprintf(stderr, "FAIL: cadence real-frame pacing out of range (avg %.2f ms)\n",
                        avg_real_interval);
                return 11;
            }
            if (cadence_ui_mismatches != 0) {
                fprintf(stderr, "FAIL: MFG cadence HUD mismatches=%zu\n",
                        cadence_ui_mismatches);
                return 11;
            }
            for (int j = 0; j < 3; ++j) {
                if (median_warp_ms[j] >= warp_gpu_limit) {
                    fprintf(stderr, "FAIL: MFG cadence warp t=%.2f GPU %.3f ms >= %.2f ms\n",
                            ts[j], median_warp_ms[j], warp_gpu_limit);
                    return 11;
                }
                if (min_psnr_t[j] < 35.0) {
                    fprintf(stderr, "FAIL: MFG cadence warp t=%.2f PSNR %.2f dB too low\n",
                            ts[j], min_psnr_t[j]);
                    return 11;
                }
            }

            free(ui_indices);
            for (int j = 0; j < 3; ++j) {
                tex_gen[j] = nil;
                tex_gen_depth[j] = nil;
                free(gen_cpu[j]);
                free(gen_depth_cpu[j]);
            }
            metal_reflex_destroy(cad_ctx);
        }

        // --- Test 9: GPU Camera Rotation Estimator from MVs (with foreground occluder) ---
        {
            const float mv_yaw = 2.5f * (float)M_PI / 180.0f;
            const float mv_pitch = -1.5f * (float)M_PI / 180.0f;
            const float est_fov = 65.0f * (float)M_PI / 180.0f;
            const float est_aspect = (float)W / (float)H;
            const float est_near = 0.1f, est_far = 100.0f;
            const float tan_y = tanf(est_fov * 0.5f);
            const float tan_x = tan_y * est_aspect;
            const float cy = cosf(mv_yaw), sy = sinf(mv_yaw);
            const float cp = cosf(mv_pitch), sp = sinf(mv_pitch);

            float *mv_cpu = malloc((size_t)W * H * 2 * sizeof(float));
            float *mv_depth_cpu = malloc((size_t)W * H * sizeof(float));
            if (!mv_cpu || !mv_depth_cpu) {
                fprintf(stderr, "FAIL: MV estimator allocation\n");
                return 12;
            }
            for (uint32_t y = 0; y < H; ++y) {
                const float cur_v = ((float)y + 0.5f) / (float)H;
                const float ndc_y = cur_v * 2.0f - 1.0f;
                for (uint32_t x = 0; x < W; ++x) {
                    const float cur_u = ((float)x + 0.5f) / (float)W;
                    const float ndc_x = cur_u * 2.0f - 1.0f;
                    float rx = ndc_x * tan_x;
                    float ry = ndc_y * tan_y;
                    float rz = 1.0f;
                    float inv = 1.0f / sqrtf(rx * rx + ry * ry + rz * rz);
                    rx *= inv; ry *= inv; rz *= inv;

                    // Same camera convention as the warp shader: p_old = R_y(yaw) R_x(pitch) p_new.
                    const float qy = cp * ry - sp * rz;
                    const float qz = sp * ry + cp * rz;
                    const float dx = cy * rx + sy * qz;
                    const float dy = qy;
                    const float dz = -sy * rx + cy * qz;
                    const float old_u = ((dx / dz) / tan_x) * 0.5f + 0.5f;
                    const float old_v = ((dy / dz) / tan_y) * 0.5f + 0.5f;

                    // Stationary screen-fixed foreground occluder in the centre
                    // (zero MV, different/near depth) over a rotating background.
                    const bool fg = (fabsf(ndc_x) <= 0.30f && fabsf(ndc_y) <= 0.30f);
                    const size_t p = (size_t)y * W + x;
                    if (fg) {
                        mv_cpu[p * 2 + 0] = 0.0f;
                        mv_cpu[p * 2 + 1] = 0.0f;
                        mv_depth_cpu[p] = ndc_depth_from_z(2.0f, est_near, est_far, true);
                    } else {
                        // Store pixel-space motion vectors; mv_scale converts to UV units.
                        mv_cpu[p * 2 + 0] = (old_u - cur_u) * (float)W;
                        mv_cpu[p * 2 + 1] = (old_v - cur_v) * (float)H;
                        mv_depth_cpu[p] = ndc_depth_from_z(10.0f, est_near, est_far, true);
                    }
                }
            }

            MTLTextureDescriptor *mv_desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float
                                                                   width:W height:H mipmapped:NO];
            mv_desc.usage = MTLTextureUsageShaderRead;
            mv_desc.storageMode = MTLStorageModeShared;
            id<MTLTexture> tex_mv = [device newTextureWithDescriptor:mv_desc];
            id<MTLTexture> tex_mv_depth = [device newTextureWithDescriptor:depth_desc];
            if (!tex_mv || !tex_mv_depth) {
                fprintf(stderr, "FAIL: MV estimator texture allocation\n");
                return 12;
            }
            [tex_mv replaceRegion:region mipmapLevel:0 withBytes:mv_cpu bytesPerRow:W * 8];
            [tex_mv_depth replaceRegion:region mipmapLevel:0
                               withBytes:mv_depth_cpu bytesPerRow:W * 4];

            const float scale_x = 1.0f / (float)W;
            const float scale_y = 1.0f / (float)H;
            float est_yaw = 0.0f, est_pitch = 0.0f;
            for (int w = 0; w < 3; ++w) {
                id<MTLCommandBuffer> wcb = [queue commandBuffer];
                if (!metal_reflex_measure_camera_from_mv(
                        ctx, (__bridge void *)wcb, (__bridge void *)tex_mv,
                        (__bridge void *)tex_mv_depth, W, H, scale_x, scale_y,
                        est_fov, est_aspect, true, &est_yaw, &est_pitch)) {
                    fprintf(stderr, "FAIL: MV estimator warmup\n");
                    return 12;
                }
            }
            double mv_samples[11];
            for (int i = 0; i < 11; ++i) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (!metal_reflex_measure_camera_from_mv(
                        ctx, (__bridge void *)cb, (__bridge void *)tex_mv,
                        (__bridge void *)tex_mv_depth, W, H, scale_x, scale_y,
                        est_fov, est_aspect, true, &est_yaw, &est_pitch)) {
                    fprintf(stderr, "FAIL: MV estimator failed\n");
                    return 12;
                }
                mv_samples[i] = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
            double mv_gpu_ms = median_double(mv_samples, 11);
            double yaw_err = fabs((double)est_yaw - (double)mv_yaw) / fabs((double)mv_yaw);
            double pitch_err = fabs((double)est_pitch - (double)mv_pitch) / fabs((double)mv_pitch);

            // Non-blocking async observe + poll path.
            id<MTLCommandBuffer> acb = [queue commandBuffer];
            if (!metal_reflex_observe_mv_async(
                    ctx, (__bridge void *)acb, (__bridge void *)tex_mv,
                    (__bridge void *)tex_mv_depth, W, H, scale_x, scale_y,
                    est_fov, est_aspect, true)) {
                fprintf(stderr, "FAIL: observe_mv_async encode failed\n");
                return 12;
            }
            [acb commit];
            [acb waitUntilCompleted];
            float async_yaw = 0.0f, async_pitch = 0.0f;
            bool got_async = false;
            uint64_t poll_deadline = now_ns() + 200000000ull;
            while (now_ns() < poll_deadline) {
                if (metal_reflex_poll_observed_camera(ctx, &async_yaw, &async_pitch)) {
                    got_async = true;
                    break;
                }
                sched_yield();
            }
            double async_yaw_err = got_async
                ? fabs((double)async_yaw - (double)mv_yaw) / fabs((double)mv_yaw)
                : 1.0;
            double async_pitch_err = got_async
                ? fabs((double)async_pitch - (double)mv_pitch) / fabs((double)mv_pitch)
                : 1.0;

            printf("  [Reflex 2 MV Camera Estimator @ 1080p] gpu=%.4f ms (med, 32x18 grid) | yaw=%.3f deg (true %.3f, err %.2f%%) pitch=%.3f deg (true %.3f, err %.2f%%) | async poll=%s err yaw %.2f%% pitch %.2f%%\n",
                   mv_gpu_ms,
                   est_yaw * 180.0f / (float)M_PI, mv_yaw * 180.0f / (float)M_PI, yaw_err * 100.0,
                   est_pitch * 180.0f / (float)M_PI, mv_pitch * 180.0f / (float)M_PI, pitch_err * 100.0,
                   got_async ? "ok" : "timeout",
                   async_yaw_err * 100.0, async_pitch_err * 100.0);

            if (mv_gpu_ms >= 0.10) {
                fprintf(stderr, "FAIL: MV estimator GPU time %.4f ms >= 0.10 ms\n", mv_gpu_ms);
                return 12;
            }
            if (yaw_err > 0.03 || pitch_err > 0.03) {
                fprintf(stderr, "FAIL: MV estimator error > 3%% (yaw %.2f%%, pitch %.2f%%)\n",
                        yaw_err * 100.0, pitch_err * 100.0);
                return 12;
            }
            if (!got_async || async_yaw_err > 0.03 || async_pitch_err > 0.03) {
                fprintf(stderr, "FAIL: async MV observation invalid (got=%d yaw_err=%.2f%% pitch_err=%.2f%%)\n",
                        got_async ? 1 : 0, async_yaw_err * 100.0, async_pitch_err * 100.0);
                return 12;
            }

            tex_mv = nil;
            tex_mv_depth = nil;
            free(mv_cpu);
            free(mv_depth_cpu);
        }

        // --- Test 10: Online Gain Auto-Calibration & Zero-Jitter Continuity ---
        {
            MetalReflexConfig cal_cfg = cfg;
            cal_cfg.enable_frame_warp = true;
            MetalReflexContext *cal_ctx =
                metal_reflex_create((__bridge void *)device, &cal_cfg);
            if (!cal_ctx) {
                fprintf(stderr, "FAIL: calibration context create\n");
                return 13;
            }

            // Uncalibrated context must stay completely still (zero earthquake).
            MetalReflexConfig still_cfg = cfg;
            still_cfg.enable_frame_warp = false;
            MetalReflexContext *still_ctx =
                metal_reflex_create((__bridge void *)device, &still_cfg);
            if (!still_ctx) {
                fprintf(stderr, "FAIL: still context create\n");
                return 13;
            }
            metal_reflex_record_live_input(still_ctx, 0.9f, 0.8f, 0.0);
            metal_reflex_record_live_input(still_ctx, 0.9f, 0.8f, 0.05);
            MetalReflexWarpParams still_params;
            if (!metal_reflex_compute_continuous_warp(
                    still_ctx, 0.0, 0.0333, W, H, fov_y,
                    (float)W / (float)H, &still_params) ||
                still_params.delta_yaw_rad != 0.0f ||
                still_params.delta_pitch_rad != 0.0f) {
                fprintf(stderr, "FAIL: uncalibrated continuous warp not zero\n");
                return 13;
            }
            metal_reflex_destroy(still_ctx);

            // Unknown game: arbitrary sensitivity, inverted X (-2.4 rad/s yaw,
            // +1.6 rad/s pitch) with outlier cut/menu frames in the stream.
            const float true_gain_yaw = -2.4f;
            const float true_gain_pitch = 1.6f;
            const double frame_dt = 1.0 / 30.0;
            for (int i = 0; i < 20; ++i) {
                float ix = 0.75f + 0.15f * sinf((float)i * 0.9f);
                float iy = 0.65f + 0.10f * cosf((float)i * 0.7f);
                float measured_yaw, measured_pitch;
                if (i == 10) {
                    // Camera cut outlier (huge angular velocity, must be rejected).
                    measured_yaw = 2.0f;
                    measured_pitch = -1.5f;
                } else if (i == 15) {
                    // Menu / ignored input (zero rotation, must be ignored).
                    measured_yaw = 0.0f;
                    measured_pitch = 0.0f;
                } else {
                    float noise_y = 1.0f + 0.01f * sinf((float)i * 1.7f);
                    float noise_p = 1.0f + 0.01f * cosf((float)i * 1.3f);
                    measured_yaw = true_gain_yaw * ix * (float)frame_dt * noise_y;
                    measured_pitch = true_gain_pitch * iy * (float)frame_dt * noise_p;
                }
                metal_reflex_feed_camera_observation(
                    cal_ctx, ix, iy, measured_yaw, measured_pitch, frame_dt);
            }

            MetalReflexStats cal_st;
            metal_reflex_get_stats(cal_ctx, &cal_st);
            double gain_yaw_err =
                fabs((double)cal_st.learned_gain_yaw - (double)true_gain_yaw) /
                fabs((double)true_gain_yaw);
            double gain_pitch_err =
                fabs((double)cal_st.learned_gain_pitch - (double)true_gain_pitch) /
                fabs((double)true_gain_pitch);
            if (gain_yaw_err > 0.05 || gain_pitch_err > 0.05 ||
                !(cal_st.learned_gain_yaw < 0.0f) ||
                !(cal_st.learned_gain_pitch > 0.0f) ||
                cal_st.camera_gain_confidence < 0.80f) {
                fprintf(stderr, "FAIL: gain auto-calibration (yaw=%.4f err=%.2f%% pitch=%.4f err=%.2f%% conf=%.3f)\n",
                        cal_st.learned_gain_yaw, gain_yaw_err * 100.0,
                        cal_st.learned_gain_pitch, gain_pitch_err * 100.0,
                        cal_st.camera_gain_confidence);
                metal_reflex_destroy(cal_ctx);
                return 13;
            }

            // High-frequency timestamped input ring (500 Hz) across the frame window.
            const float live_x = 0.8f;
            const float live_y = 0.7f;
            for (int k = 0; k <= 100; ++k) {
                metal_reflex_record_live_input(cal_ctx, live_x, live_y, (double)k * 0.002);
            }
            const double render_t = 0.1;
            const double present_period = 1.0 / 30.0;
            const int dir_y = (cal_st.learned_gain_yaw * live_x > 0.0f) ? 1 : -1;
            const int dir_p = (cal_st.learned_gain_pitch * live_y > 0.0f) ? 1 : -1;
            double prev_progress_deg = 0.0;
            float prev_yaw = 0.0f, prev_pitch = 0.0f;
            int backward_steps = 0;
            double max_jitter_deg = 0.0;
            double angles_deg[4] = { 0.0, 0.0, 0.0, 0.0 };
            for (int j = 0; j < 4; ++j) {
                const double t_frac = 0.25 * (double)(j + 1);
                const double present_t = render_t + t_frac * present_period;
                MetalReflexWarpParams cp;
                if (!metal_reflex_compute_continuous_warp(
                        cal_ctx, render_t, present_t, W, H, fov_y,
                        (float)W / (float)H, &cp) ||
                    cp.width != W || cp.height != H ||
                    fabsf(cp.fov_y_rad - fov_y) > 1e-6f) {
                    fprintf(stderr, "FAIL: continuous warp invalid at t=%.2f\n", t_frac);
                    metal_reflex_destroy(cal_ctx);
                    return 13;
                }
                const float max_warp_rad = 3.5f * (float)M_PI / 180.0f;
                if (fabsf(cp.delta_yaw_rad) > max_warp_rad + 1e-5f ||
                    fabsf(cp.delta_pitch_rad) > max_warp_rad + 1e-5f) {
                    fprintf(stderr, "FAIL: continuous warp exceeds 3.5 deg clamp\n");
                    metal_reflex_destroy(cal_ctx);
                    return 13;
                }
                const double progress_deg =
                    ((double)cp.delta_yaw_rad * (double)dir_y +
                     (double)cp.delta_pitch_rad * (double)dir_p) * 180.0 / M_PI;
                angles_deg[j] = progress_deg;
                if (j > 0) {
                    const double step_progress = progress_deg - prev_progress_deg;
                    const double step_yaw =
                        ((double)cp.delta_yaw_rad - (double)prev_yaw) *
                        (double)dir_y * 180.0 / M_PI;
                    const double step_pitch =
                        ((double)cp.delta_pitch_rad - (double)prev_pitch) *
                        (double)dir_p * 180.0 / M_PI;
                    if (!(step_progress > 0.0) || !(step_yaw > 0.0) || !(step_pitch > 0.0)) {
                        backward_steps++;
                    }
                    double jitter = 0.0;
                    if (step_progress < 0.0) jitter = fmax(jitter, -step_progress);
                    if (step_yaw < 0.0) jitter = fmax(jitter, -step_yaw);
                    if (step_pitch < 0.0) jitter = fmax(jitter, -step_pitch);
                    if (jitter > max_jitter_deg) max_jitter_deg = jitter;
                }
                prev_progress_deg = progress_deg;
                prev_yaw = cp.delta_yaw_rad;
                prev_pitch = cp.delta_pitch_rad;
            }

            printf("  [Online Camera Gain Calibration 20 frames] learned_yaw=%.4f (true %.2f, err %.2f%%) learned_pitch=%.4f (true %.2f, err %.2f%%) confidence=%.3f\n",
                   cal_st.learned_gain_yaw, true_gain_yaw, gain_yaw_err * 100.0,
                   cal_st.learned_gain_pitch, true_gain_pitch, gain_pitch_err * 100.0,
                   cal_st.camera_gain_confidence);
            printf("  [Continuous Late-Latch Warp t=0.25..1.0] total_angle_deg=[%.4f, %.4f, %.4f, %.4f] | backward_steps=%d | max_jitter_deg=%.5f\n",
                   angles_deg[0], angles_deg[1], angles_deg[2], angles_deg[3],
                   backward_steps, max_jitter_deg);
            if (backward_steps != 0 || !(max_jitter_deg < 0.05)) {
                fprintf(stderr, "FAIL: continuous warp not strictly monotonic (backward=%d max_jitter=%.5f deg)\n",
                        backward_steps, max_jitter_deg);
                metal_reflex_destroy(cal_ctx);
                return 13;
            }
            metal_reflex_destroy(cal_ctx);
        }

        // --- Test 11 (v0.6): Zero-Stretched-Border Overscan + Mirrored-Blur OOB Fallback ---
        {
            const float yaw_v6 = 2.2f * (float)M_PI / 180.0f;
            const float pitch_v6 = -0.8f * (float)M_PI / 180.0f;
            const float aspect_v6 = (float)W / (float)H;
            render_panorama(old_cpu, W, H, 0.0f, 0.0f, fov_y);
            [tex_in replaceRegion:region mipmapLevel:0 withBytes:old_cpu bytesPerRow:W * 4];

            // 11a. Required overscan solver for perspective-rotated 16:9 corners at 2.2 deg yaw + 0.8 deg pitch
            // shifts by ~(1 + tan_x^2)*yaw / tan_x (~7.8%), so exact zoom sits around ~1.08x.
            float req_z = metal_reflex_compute_required_overscan(yaw_v6, pitch_v6, fov_y, aspect_v6, 1.12f);
            if (!(req_z > 1.04f && req_z < 1.11f)) {
                fprintf(stderr, "FAIL: required overscan out of expected range (%.5f)\n", req_z);
                return 14;
            }

            // 11b. GPU warp with auto_overscan=true: verify left/right edge columns are NOT constant horizontal streaks!
            MetalReflexWarpParams owp = {
                .width = W, .height = H,
                .delta_yaw_rad = yaw_v6,
                .delta_pitch_rad = pitch_v6,
                .fov_y_rad = fov_y,
                .aspect = aspect_v6,
                .auto_overscan = true,
                .max_overscan_zoom = 1.12f,
            };
            id<MTLCommandBuffer> ocb = [queue commandBuffer];
            if (!metal_reflex_encode_frame_warp(ctx, (__bridge void *)ocb,
                    (__bridge void *)tex_in, (__bridge void *)tex_out, &owp)) {
                fprintf(stderr, "FAIL: overscan warp encode failed\n");
                return 14;
            }
            [ocb commit];
            [ocb waitUntilCompleted];
            [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];

            double src_hgrad = 0.0;
            size_t edge_cnt = 0;
            for (uint32_t y = 32; y < H - 32; y += 2) {
                for (uint32_t x = W - 26; x < W - 2; ++x) {
                    size_t i0 = ((size_t)y * W + x) * 4;
                    size_t i1 = ((size_t)y * W + (x + 1)) * 4;
                    double d = fabs((double)old_cpu[i1] - (double)old_cpu[i0]) +
                               fabs((double)old_cpu[i1 + 1] - (double)old_cpu[i0 + 1]) +
                               fabs((double)old_cpu[i1 + 2] - (double)old_cpu[i0 + 2]);
                    src_hgrad += d / 3.0;
                    edge_cnt++;
                }
            }
            src_hgrad /= (double)edge_cnt;

            // Measure horizontal pixel-to-pixel energy across the 24-pixel right edge strip (exposed by +yaw).
            // A 1-pixel stretched column has ~0.00 horizontal gradient; valid overscan content matches source texture energy.
            double edge_hgrad_overscan = 0.0;
            for (uint32_t y = 32; y < H - 32; y += 2) {
                for (uint32_t x = W - 26; x < W - 2; ++x) {
                    size_t i0 = ((size_t)y * W + x) * 4;
                    size_t i1 = ((size_t)y * W + (x + 1)) * 4;
                    double d = fabs((double)out_cpu[i1] - (double)out_cpu[i0]) +
                               fabs((double)out_cpu[i1 + 1] - (double)out_cpu[i0 + 1]) +
                               fabs((double)out_cpu[i1 + 2] - (double)out_cpu[i0 + 2]);
                    edge_hgrad_overscan += d / 3.0;
                }
            }
            edge_hgrad_overscan /= (double)edge_cnt;

            // 11c. GPU warp with auto_overscan=false (fallback mirrored-repeat + directional blur):
            // verify the exposed right strip STILL has real horizontal texture variation (no 1-pixel flat streak).
            owp.auto_overscan = false;
            owp.overscan_zoom = 1.0f;
            id<MTLCommandBuffer> mcb = [queue commandBuffer];
            if (!metal_reflex_encode_frame_warp(ctx, (__bridge void *)mcb,
                    (__bridge void *)tex_in, (__bridge void *)tex_out, &owp)) {
                fprintf(stderr, "FAIL: mirrored-blur OOB warp encode failed\n");
                return 14;
            }
            [mcb commit];
            [mcb waitUntilCompleted];
            [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
            double edge_hgrad_mirror = 0.0;
            for (uint32_t y = 32; y < H - 32; y += 2) {
                for (uint32_t x = W - 26; x < W - 2; ++x) {
                    size_t i0 = ((size_t)y * W + x) * 4;
                    size_t i1 = ((size_t)y * W + (x + 1)) * 4;
                    double d = fabs((double)out_cpu[i1] - (double)out_cpu[i0]) +
                               fabs((double)out_cpu[i1 + 1] - (double)out_cpu[i0 + 1]) +
                               fabs((double)out_cpu[i1 + 2] - (double)out_cpu[i0 + 2]);
                    edge_hgrad_mirror += d / 3.0;
                }
            }
            edge_hgrad_mirror /= (double)edge_cnt;

            printf("  [v0.6 Overscan + Mirrored-Blur Edge Guard @ 2.2 deg] req_zoom=%.4fx | src_hgrad=%.3f | overscan_hgrad=%.3f | mirrored_hgrad=%.3f\n",
                   req_z, src_hgrad, edge_hgrad_overscan, edge_hgrad_mirror);
            if (!(edge_hgrad_overscan > 0.5 * src_hgrad) || !(edge_hgrad_mirror > 0.5 * src_hgrad)) {
                fprintf(stderr, "FAIL: edge strip appears flat/stretched (src=%.3f overscan=%.3f mirror=%.3f)\n",
                        src_hgrad, edge_hgrad_overscan, edge_hgrad_mirror);
                return 14;
            }
        }

        // --- Test 12 (v0.6): Complementary Lead-Buffer Continuity Under 2-Frame Game Lag ---
        {
            MetalReflexConfig lcfg = {
                .max_frames_in_flight = 1,
                .safety_margin_ms = 0.75,
                .ema_alpha = 0.25,
                .enable_frame_warp = false,
            };
            MetalReflexContext *lctx = metal_reflex_create((__bridge void *)device, &lcfg);
            if (!lctx) {
                fprintf(stderr, "FAIL: lead-buffer context create failed\n");
                return 15;
            }
            const double true_rad_per_px = 0.00055;
            const double frame_dt = 1.0 / 30.0;
            double sim_t = 0.0;

            // Phase 1: Calibrate over 24 steady right-turn frames with 2-frame game pipeline lag.
            double m_hist[32] = {0};
            for (int f = 0; f < 26; ++f) {
                double dm = 45.0;
                m_hist[f] = dm;
                metal_reflex_record_relative_delta(lctx, dm, 0.0, sim_t);
                double obs_yaw = (f >= 2) ? (m_hist[f - 2] * true_rad_per_px) : 0.0;
                metal_reflex_on_real_frame_observed(lctx, (float)obs_yaw, 0.0f, frame_dt);
                sim_t += frame_dt;
            }
            MetalReflexStats lst;
            metal_reflex_get_stats(lctx, &lst);
            double rel_err = fabs((double)lst.mouse_rad_per_count_x - true_rad_per_px) / true_rad_per_px;
            if (!lst.mouse_calib_locked || lst.mouse_calib_samples < 16u || rel_err > 0.05) {
                fprintf(stderr, "FAIL: delay-aligned mouse calibration failed (locked=%d n=%u gain=%.6f err=%.2f%%)\n",
                        lst.mouse_calib_locked, lst.mouse_calib_samples, lst.mouse_rad_per_count_x, rel_err * 100.0);
                metal_reflex_destroy(lctx);
                return 15;
            }

            // Let lead buffer settle to rest before onset test.
            for (int s = 0; s < 40; ++s) {
                MetalReflexWarpParams wp;
                metal_reflex_on_real_frame_observed(lctx, 0.0f, 0.0f, frame_dt);
                for (int k = 0; k < 4; ++k) {
                    sim_t += frame_dt * 0.25;
                    metal_reflex_compute_lead_warp(lctx, 4, sim_t, W, H, fov_y, (float)W / (float)H, &wp);
                }
            }

            // Phase 2: 2-frame lagged start -> steady -> stop -> reverse across 16 real frames (64 subframes @ 120 FPS).
            const double mouse_v[16] = { 0, 0, 40, 80, 100, 100, 100, 60, 0, 0, 0, -90, -90, 0, 0, 0 };
            double theta_real[16] = {0};
            for (int f = 1; f < 16; ++f) {
                double dm_src = (f >= 2) ? mouse_v[f - 2] : 0.0;
                double sgn = dm_src >= 0.0 ? 1.0 : -1.0;
                double dth = fabs(dm_src) > 0.0 ? (sgn * 0.00060 * pow(fabs(dm_src), 0.90)) : 0.0;
                theta_real[f] = theta_real[f - 1] + dth;
            }

            double prev_disp = 0.0;
            double max_back_deg = 0.0;
            double first_resp_ms = -1.0;
            float max_zoom_seen = 1.0f;
            float final_warp_deg = 0.0f;
            for (int f = 1; f < 16; ++f) {
                double obs_curr = theta_real[f] - theta_real[f - 1];
                double obs_avail = (f >= 2) ? (theta_real[f - 1] - theta_real[f - 2]) : 0.0;
                metal_reflex_on_real_frame_observed(lctx, (float)obs_avail, 0.0f, frame_dt);
                for (int k = 0; k < 4; ++k) {
                    const double t_frac = 0.25 * (double)(k + 1);
                    sim_t += frame_dt * 0.25;
                    const double dm_step = (f + 1 < 16) ? (0.25 * mouse_v[f + 1]) : 0.0;
                    if (dm_step != 0.0) {
                        metal_reflex_record_relative_delta(lctx, dm_step, 0.0, sim_t);
                    }
                    MetalReflexWarpParams wp;
                    if (!metal_reflex_compute_lead_warp(lctx, 4, sim_t, W, H, fov_y, (float)W / (float)H, &wp)) {
                        fprintf(stderr, "FAIL: compute_lead_warp returned false\n");
                        metal_reflex_destroy(lctx);
                        return 15;
                    }
                    if (wp.overscan_zoom > max_zoom_seen) max_zoom_seen = wp.overscan_zoom;
                    final_warp_deg = fabsf(wp.delta_yaw_rad) * 180.0f / (float)M_PI;
                    double baked = theta_real[f - 1] + t_frac * obs_curr;
                    double disp = baked + (double)wp.delta_yaw_rad;
                    double step = disp - prev_disp;
                    if (f >= 2 && f <= 7 && step < -1e-4) {
                        double bd = fabs(step) * 180.0 / M_PI;
                        if (bd > max_back_deg) max_back_deg = bd;
                    }
                    if (f >= 11 && f <= 13 && step > 1e-4) {
                        double bd = fabs(step) * 180.0 / M_PI;
                        if (bd > max_back_deg) max_back_deg = bd;
                    }
                    if (first_resp_ms < 0.0 && f >= 1 && (f > 1 || k >= 0) && disp > 0.005) {
                        // Frame f=1 subframes read mouse_v[2]=40 (the onset!).
                        first_resp_ms = ((double)(f - 1) + t_frac) * frame_dt * 1000.0;
                    }
                    prev_disp = disp;
                }
            }
            printf("  [v0.6 Lead-Buffer Zero-Jitter Control Law] calib_err=%.2f%% locked=%d | max_backward_jump=%.4f deg | onset=%.1f ms | max_overscan=%.4fx | rest_warp=%.4f deg\n",
                   rel_err * 100.0, lst.mouse_calib_locked, max_back_deg, first_resp_ms, max_zoom_seen, final_warp_deg);
            if (!(max_back_deg < 0.12) || !(first_resp_ms > 0.0 && first_resp_ms <= 20.0) || !(final_warp_deg < 0.08f)) {
                fprintf(stderr, "FAIL: lead-buffer continuity/latency check failed (back=%.4f deg onset=%.1f ms rest=%.4f deg)\n",
                        max_back_deg, first_resp_ms, final_warp_deg);
                metal_reflex_destroy(lctx);
                return 15;
            }
            metal_reflex_destroy(lctx);
        }

        // --- Test 13 (v0.7): Third-Person Foreground-Anchored Depth-Gated Reflex 2 Warp ---
        {
            const float tp_yaw = 2.5f * (float)M_PI / 180.0f;
            const float tp_pitch = -0.5f * (float)M_PI / 180.0f;
            const float fg_z = 2.0f;
            const float bg_z = 20.0f;
            const float fg_ndc = ndc_depth_from_z(fg_z, near_plane, far_plane, true);
            const float bg_ndc = ndc_depth_from_z(bg_z, near_plane, far_plane, true);

            // Render rotating background + centered foreground character box (300x500 px at z=2.0m).
            render_panorama(old_cpu, W, H, 0.0f, 0.0f, fov_y);
            render_panorama(gt_cpu, W, H, tp_yaw, tp_pitch, fov_y);
            const uint32_t cx0 = W / 2 - 120, cx1 = W / 2 + 120;
            const uint32_t cy0 = H / 2 - 200, cy1 = H / 2 + 240;
            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    size_t i = (size_t)y * W + x;
                    bool in_char = (x >= cx0 && x < cx1 && y >= cy0 && y < cy1);
                    depth_cpu[i] = in_char ? fg_ndc : bg_ndc;
                    if (in_char) {
                        uint8_t r = (uint8_t)(210 + ((x + y) & 15));
                        uint8_t g = 40, b = 35;
                        old_cpu[i * 4 + 0] = r; old_cpu[i * 4 + 1] = g; old_cpu[i * 4 + 2] = b; old_cpu[i * 4 + 3] = 255;
                        gt_cpu[i * 4 + 0] = r;  gt_cpu[i * 4 + 1] = g;  gt_cpu[i * 4 + 2] = b;  gt_cpu[i * 4 + 3] = 255;
                    }
                }
            }
            [tex_in replaceRegion:region mipmapLevel:0 withBytes:old_cpu bytesPerRow:W * 4];
            [tex_depth replaceRegion:region mipmapLevel:0 withBytes:depth_cpu bytesPerRow:W * 4];

            MetalReflexWarpParams tp_wp = {
                .width = W, .height = H,
                .delta_yaw_rad = tp_yaw,
                .delta_pitch_rad = tp_pitch,
                .fov_y_rad = fov_y,
                .aspect = (float)W / (float)H,
                .depth_reversed_z = true,
                .near_plane = near_plane,
                .far_plane = far_plane,
                .foreground_lock_depth_m = 4.0f,
            };
            id<MTLCommandBuffer> tcb = [queue commandBuffer];
            if (!metal_reflex_encode_frame_warp_ex(ctx, (__bridge void *)tcb,
                    (__bridge void *)tex_in, (__bridge void *)tex_depth, NULL,
                    (__bridge void *)tex_out, &tp_wp)) {
                fprintf(stderr, "FAIL: v0.7 foreground-anchored warp encode failed\n");
                return 16;
            }
            [tcb commit];
            [tcb waitUntilCompleted];
            double tp_gpu_ms = (tcb.GPUEndTime - tcb.GPUStartTime) * 1000.0;
            [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];

            size_t fg_mismatches = 0, fg_boundary_pixels = 0, fg_boundary_changed = 0;
            size_t bg_leaks = 0, bg_cnt = 0;
            double bg_mse = 0.0;
            for (uint32_t y = 48; y < H - 48; ++y) {
                for (uint32_t x = 48; x < W - 48; ++x) {
                    size_t i = (size_t)y * W + x;
                    bool in_char = (x >= cx0 && x < cx1 && y >= cy0 && y < cy1);
                    if (in_char) {
                        bool interior = (x >= cx0 + 1 && x + 2 <= cx1 &&
                                         y >= cy0 + 1 && y + 2 <= cy1);
                        bool changed = false;
                        for (int c = 0; c < 3; ++c) {
                            if (abs((int)out_cpu[i * 4 + c] - (int)old_cpu[i * 4 + c]) > 1) {
                                changed = true;
                                break;
                            }
                        }
                        if (interior) {
                            if (changed) fg_mismatches++;
                        } else {
                            fg_boundary_pixels++;
                            if (changed) fg_boundary_changed++;
                        }
                    } else {
                        // Exclude narrow 64px band directly behind the character where bg was occluded in old_cpu.
                        bool far_from_char = (x + 64 < cx0 || x > cx1 + 64 || y + 32 < cy0 || y > cy1 + 32);
                        if (out_cpu[i * 4 + 0] > 195 && out_cpu[i * 4 + 1] < 60 && out_cpu[i * 4 + 2] < 60) {
                            bg_leaks++;
                        }
                        if (far_from_char) {
                            for (int c = 0; c < 3; ++c) {
                                double d = (double)out_cpu[i * 4 + c] - (double)gt_cpu[i * 4 + c];
                                bg_mse += d * d;
                                bg_cnt++;
                            }
                        }
                    }
                }
            }
            double bg_psnr = bg_cnt ? 10.0 * log10((255.0 * 255.0) / (bg_mse / (double)bg_cnt)) : 99.0;
            printf("  [v0.8 3rd-Person Foreground-Anchored Warp + 2px Feather @ 1080p] gpu=%.3f ms | fg_interior_mismatches=%zu (0=zero character shake!) | fg_boundary_pixels=%zu feathered=%zu | bg_char_leaks=%zu | bg_PSNR=%.2f dB\n",
                   tp_gpu_ms, fg_mismatches, fg_boundary_pixels, fg_boundary_changed,
                   bg_leaks, bg_psnr);
            if (fg_mismatches != 0 || fg_boundary_changed == 0 ||
                bg_leaks != 0 || bg_psnr < 44.0) {
                fprintf(stderr, "FAIL: v0.8 foreground-anchored warp check failed (fg_int_mis=%zu boundary_changed=%zu/%zu leaks=%zu bg_psnr=%.2f)\n",
                        fg_mismatches, fg_boundary_changed, fg_boundary_pixels, bg_leaks, bg_psnr);
                return 16;
            }
        }

        // --- Test 14 (v0.8): Coupled x10 Zero-Holdback Extrapolation + Residual Warp ---
        {
            const double real_period_ms = 1000.0 / 30.0;
            const double subframe_ms = real_period_ms / 10.0; // 3.333 ms @ 300 FPS
            const double theta_yaw_deg = 0.6;
            const double theta_pitch_deg = 0.25;
            const float theta_yaw = (float)(theta_yaw_deg * M_PI / 180.0);
            const float theta_pitch = (float)(theta_pitch_deg * M_PI / 180.0);
            const float aspect14 = (float)W / (float)H;

            MetalReflexExtrapWarpInput ei;
            memset(&ei, 0, sizeof(ei));
            ei.width = W; ei.height = H;
            ei.fov_y_rad = fov_y; ei.aspect = aspect14;
            ei.extrap_obs_yaw_rad = theta_yaw;
            ei.extrap_obs_pitch_rad = theta_pitch;
            ei.max_overscan_zoom = 1.12f;

            // Steady turn: live delta == alpha * extrap_obs => residual == 0.
            double max_steady_deg = 0.0;
            float steady_zoom_max = 1.0f;
            for (int k = 1; k <= 9; ++k) {
                const float alpha = (float)k / 10.0f;
                ei.alpha = alpha;
                ei.delta_yaw_rad = (float)((double)alpha * (double)theta_yaw);
                ei.delta_pitch_rad = (float)((double)alpha * (double)theta_pitch);
                MetalReflexWarpParams p14;
                if (!metal_reflex_compute_extrap_residual_warp(ctx, &ei, &p14)) {
                    fprintf(stderr, "FAIL: extrap residual rejected steady input\n");
                    return 17;
                }
                const double ey = fabs((double)p14.delta_yaw_rad) * 180.0 / M_PI;
                const double ep = fabs((double)p14.delta_pitch_rad) * 180.0 / M_PI;
                if (ey > max_steady_deg) max_steady_deg = ey;
                if (ep > max_steady_deg) max_steady_deg = ep;
                if (p14.overscan_zoom > steady_zoom_max) steady_zoom_max = p14.overscan_zoom;
            }
            if (!(max_steady_deg < 0.01)) {
                fprintf(stderr, "FAIL: steady-turn residual too large (%.5f deg)\n", max_steady_deg);
                return 17;
            }

            // Sudden stop: live delta = 0 while extrapolation predicts alpha * theta.
            double stop_overshoot_deg = 0.0;
            for (int k = 1; k <= 9; ++k) {
                const float alpha = (float)k / 10.0f;
                ei.alpha = alpha;
                ei.delta_yaw_rad = 0.0f;
                ei.delta_pitch_rad = 0.0f;
                MetalReflexWarpParams p14;
                if (!metal_reflex_compute_extrap_residual_warp(ctx, &ei, &p14)) {
                    fprintf(stderr, "FAIL: extrap residual rejected stop input\n");
                    return 17;
                }
                const double corr_y = (double)p14.delta_yaw_rad * 180.0 / M_PI;
                const double corr_p = (double)p14.delta_pitch_rad * 180.0 / M_PI;
                const double oy = fabs((double)alpha * theta_yaw_deg + corr_y);
                const double op = fabs((double)alpha * theta_pitch_deg + corr_p);
                if (oy > stop_overshoot_deg) stop_overshoot_deg = oy;
                if (op > stop_overshoot_deg) stop_overshoot_deg = op;
            }
            if (!(stop_overshoot_deg < 0.08)) {
                fprintf(stderr, "FAIL: sudden-stop overshoot %.5f deg >= 0.08 deg\n",
                        stop_overshoot_deg);
                return 17;
            }

            // Hard reversal mid-frame at alpha_rev = 0.30 from +theta to -theta.
            const double alpha_rev = 0.30;
            const double rev_time_ms = alpha_rev * real_period_ms;
            double reversal_latency_ms = -1.0;
            double prev_disp_deg = 0.0;
            double max_rev_err_deg = 0.0;
            for (int k = 1; k <= 9; ++k) {
                const double alpha = 0.1 * (double)k;
                const double live_deg = (alpha <= alpha_rev)
                    ? alpha * theta_yaw_deg
                    : (2.0 * alpha_rev - alpha) * theta_yaw_deg;
                ei.alpha = (float)alpha;
                ei.delta_yaw_rad = (float)(live_deg * M_PI / 180.0);
                ei.delta_pitch_rad = (float)(alpha * theta_pitch_deg * M_PI / 180.0);
                MetalReflexWarpParams p14;
                if (!metal_reflex_compute_extrap_residual_warp(ctx, &ei, &p14)) {
                    fprintf(stderr, "FAIL: extrap residual rejected reversal input\n");
                    return 17;
                }
                const double corr_y = (double)p14.delta_yaw_rad * 180.0 / M_PI;
                const double corr_p = (double)p14.delta_pitch_rad * 180.0 / M_PI;
                const double base_deg = alpha * theta_yaw_deg;
                const double disp_deg = base_deg + corr_y;
                const double live_p_deg = alpha * theta_pitch_deg;
                const double disp_p_deg = live_p_deg + corr_p;
                const double err = fmax(fabs(disp_deg - live_deg),
                                        fabs(disp_p_deg - live_p_deg));
                if (err > max_rev_err_deg) max_rev_err_deg = err;
                if (alpha > alpha_rev && reversal_latency_ms < 0.0 &&
                    disp_deg < prev_disp_deg - 1e-6) {
                    reversal_latency_ms = alpha * real_period_ms - rev_time_ms;
                }
                prev_disp_deg = disp_deg;
            }
            if (reversal_latency_ms < 0.0 ||
                reversal_latency_ms > subframe_ms + 1e-3) {
                fprintf(stderr, "FAIL: reversal response latency %.3f ms > %.3f ms\n",
                        reversal_latency_ms, subframe_ms);
                return 17;
            }

            // Context-driven mode: derive live delta from calibrated live input ring
            // and timestamped relative pointer delta ring.
            MetalReflexConfig ectx_cfg = {
                .max_frames_in_flight = 1,
                .safety_margin_ms = 0.5,
                .ema_alpha = 0.25,
                .enable_frame_warp = false,
                .target_fps = 0.0,
            };
            MetalReflexContext *ectx =
                metal_reflex_create((__bridge void *)device, &ectx_cfg);
            if (!ectx) {
                fprintf(stderr, "FAIL: extrap context create\n");
                return 17;
            }
            const double fdt = 1.0 / 30.0;
            for (int i = 0; i < 20; ++i) {
                const float measured_yaw = -1.8f * 0.8f * (float)fdt;
                const float measured_pitch = 1.1f * 0.5f * (float)fdt;
                metal_reflex_feed_camera_observation(
                    ectx, 0.8f, 0.5f, measured_yaw, measured_pitch, fdt);
            }
            for (int k = 0; k <= 20; ++k) {
                metal_reflex_record_live_input(ectx, 0.8f, 0.5f, (double)k * 0.001);
            }
            MetalReflexStats est;
            metal_reflex_get_stats(ectx, &est);
            const double exp_yaw = (double)est.learned_gain_yaw * 0.8 * 0.02 *
                                   (double)est.camera_gain_confidence;
            const double exp_pitch = (double)est.learned_gain_pitch * 0.5 * 0.02 *
                                     (double)est.camera_gain_confidence;
            MetalReflexExtrapWarpInput ci;
            memset(&ci, 0, sizeof(ci));
            ci.width = W; ci.height = H; ci.fov_y_rad = fov_y; ci.aspect = aspect14;
            ci.alpha = 0.5f;
            ci.extrap_obs_yaw_rad = (float)(exp_yaw / 0.5);
            ci.extrap_obs_pitch_rad = (float)(exp_pitch / 0.5);
            ci.use_context_input = true;
            ci.frame_render_time_s = 0.0;
            ci.present_time_s = 0.02;
            MetalReflexWarpParams cp14;
            if (!metal_reflex_compute_extrap_residual_warp(ectx, &ci, &cp14)) {
                fprintf(stderr, "FAIL: context extrap residual rejected\n");
                metal_reflex_destroy(ectx);
                return 17;
            }
            const double ctx_ring_err_deg = fmax(
                fabs((double)cp14.delta_yaw_rad) * 180.0 / M_PI,
                fabs((double)cp14.delta_pitch_rad) * 180.0 / M_PI);
            if (!(ctx_ring_err_deg < 0.01)) {
                fprintf(stderr, "FAIL: context input-ring residual %.5f deg\n",
                        ctx_ring_err_deg);
                metal_reflex_destroy(ectx);
                return 17;
            }

            const double true_rad_per_px = 0.0005;
            double mt = 1.0;
            for (int f = 0; f < 26; ++f) {
                const double dm = 40.0;
                metal_reflex_record_relative_delta(ectx, dm, 0.0, mt);
                const double obs_yaw = (f >= 2) ? dm * true_rad_per_px : 0.0;
                metal_reflex_on_real_frame_observed(
                    ectx, (float)obs_yaw, 0.0f, fdt);
                mt += fdt;
            }
            const double rt = 2.0, pt = 2.005;
            metal_reflex_record_relative_delta(ectx, 0.0, 0.0, rt);
            metal_reflex_record_relative_delta(ectx, 25.0, 0.0, pt);
            metal_reflex_get_stats(ectx, &est);
            if (!est.mouse_calib_locked) {
                fprintf(stderr, "FAIL: context mouse calibration did not lock\n");
                metal_reflex_destroy(ectx);
                return 17;
            }
            const double exp_yaw2 =
                (double)est.learned_gain_yaw * 0.8 * (pt - rt) *
                    (double)est.camera_gain_confidence +
                25.0 * (double)est.mouse_rad_per_count_x;
            const double exp_pitch2 =
                (double)est.learned_gain_pitch * 0.5 * (pt - rt) *
                (double)est.camera_gain_confidence;
            MetalReflexExtrapWarpInput mi14;
            memset(&mi14, 0, sizeof(mi14));
            mi14.width = W; mi14.height = H;
            mi14.fov_y_rad = fov_y; mi14.aspect = aspect14;
            mi14.alpha = 0.5f;
            mi14.extrap_obs_yaw_rad = (float)(exp_yaw2 / 0.5);
            mi14.extrap_obs_pitch_rad = (float)(exp_pitch2 / 0.5);
            mi14.use_context_input = true;
            mi14.frame_render_time_s = rt;
            mi14.present_time_s = pt;
            MetalReflexWarpParams mp14;
            if (!metal_reflex_compute_extrap_residual_warp(ectx, &mi14, &mp14)) {
                fprintf(stderr, "FAIL: context mouse extrap residual rejected\n");
                metal_reflex_destroy(ectx);
                return 17;
            }
            const double ctx_mouse_err_deg = fmax(
                fabs((double)mp14.delta_yaw_rad) * 180.0 / M_PI,
                fabs((double)mp14.delta_pitch_rad) * 180.0 / M_PI);
            if (!(ctx_mouse_err_deg < 0.01)) {
                fprintf(stderr, "FAIL: context mouse residual %.5f deg\n",
                        ctx_mouse_err_deg);
                metal_reflex_destroy(ectx);
                return 17;
            }
            metal_reflex_destroy(ectx);

            // Invalid input checks.
            MetalReflexWarpParams bp14;
            MetalReflexExtrapWarpInput badi = ei;
            badi.width = 0;
            if (metal_reflex_compute_extrap_residual_warp(ctx, NULL, &bp14) ||
                metal_reflex_compute_extrap_residual_warp(ctx, &badi, &bp14)) {
                fprintf(stderr, "FAIL: extrap residual accepted invalid input\n");
                return 17;
            }

            // GPU: residual warp (sudden-stop alpha=0.9) with foreground character lock.
            MetalReflexExtrapWarpInput gi14;
            memset(&gi14, 0, sizeof(gi14));
            gi14.width = W; gi14.height = H;
            gi14.fov_y_rad = fov_y; gi14.aspect = aspect14;
            gi14.alpha = 0.9f;
            gi14.delta_yaw_rad = 0.0f;
            gi14.delta_pitch_rad = 0.0f;
            gi14.extrap_obs_yaw_rad = theta_yaw;
            gi14.extrap_obs_pitch_rad = theta_pitch;
            gi14.near_plane = near_plane;
            gi14.far_plane = far_plane;
            gi14.depth_reversed_z = true;
            gi14.has_depth = true;
            gi14.foreground_lock_depth_m = 4.0f;
            MetalReflexWarpParams gwp14;
            if (!metal_reflex_compute_extrap_residual_warp(ctx, &gi14, &gwp14)) {
                fprintf(stderr, "FAIL: GPU residual params rejected\n");
                return 17;
            }
            id<MTLCommandBuffer> gcb14 = [queue commandBuffer];
            if (!metal_reflex_encode_frame_warp_ex(ctx, (__bridge void *)gcb14,
                    (__bridge void *)tex_in, (__bridge void *)tex_depth, NULL,
                    (__bridge void *)tex_out, &gwp14)) {
                fprintf(stderr, "FAIL: GPU residual warp encode failed\n");
                return 17;
            }
            [gcb14 commit];
            [gcb14 waitUntilCompleted];
            const double residual_gpu_ms =
                (gcb14.GPUEndTime - gcb14.GPUStartTime) * 1000.0;
            [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
            const uint32_t fgcx0 = W / 2 - 120, fgcx1 = W / 2 + 120;
            const uint32_t fgcy0 = H / 2 - 200, fgcy1 = H / 2 + 240;
            size_t fg14_interior_mismatches = 0, fg14_interior_pixels = 0;
            size_t fg14_bg_leaks = 0, fg14_bg_changed = 0;
            const float inv_z14 = (gwp14.overscan_zoom > 1.0f && gwp14.overscan_zoom <= 1.25f)
                ? (1.0f / gwp14.overscan_zoom) : 1.0f;
            for (uint32_t y = 48; y < H - 48; ++y) {
                for (uint32_t x = 48; x < W - 48; ++x) {
                    const size_t i = (size_t)y * W + x;
                    const float ux = ((float)x + 0.5f) / (float)W;
                    const float uy = ((float)y + 0.5f) / (float)H;
                    const float zx = ((ux - 0.5f) * inv_z14 + 0.5f) * (float)W - 0.5f;
                    const float zy = ((uy - 0.5f) * inv_z14 + 0.5f) * (float)H - 0.5f;
                    const int zxi = (int)llroundf(zx);
                    const int zyi = (int)llroundf(zy);
                    const bool in_char =
                        (zxi >= (int)fgcx0 && zxi < (int)fgcx1 && zyi >= (int)fgcy0 && zyi < (int)fgcy1);
                    if (in_char) {
                        const bool interior =
                            (zxi >= (int)fgcx0 + 3 && zxi + 4 <= (int)fgcx1 &&
                             zyi >= (int)fgcy0 + 3 && zyi + 4 <= (int)fgcy1);
                        if (!interior) continue;
                        fg14_interior_pixels++;
                        const int x0 = (int)floorf(zx), y0 = (int)floorf(zy);
                        const float fx = zx - (float)x0, fy = zy - (float)y0;
                        const size_t i00 = (size_t)y0 * W + (size_t)x0;
                        const size_t i10 = i00 + 1, i01 = i00 + W, i11 = i01 + 1;
                        for (int c = 0; c < 3; ++c) {
                            const float exp_c =
                                (1.0f - fx) * (1.0f - fy) * (float)old_cpu[i00 * 4 + c] +
                                fx * (1.0f - fy) * (float)old_cpu[i10 * 4 + c] +
                                (1.0f - fx) * fy * (float)old_cpu[i01 * 4 + c] +
                                fx * fy * (float)old_cpu[i11 * 4 + c];
                            if (fabsf((float)out_cpu[i * 4 + c] - exp_c) > 3.0f) {
                                fg14_interior_mismatches++;
                                break;
                            }
                        }
                    } else {
                        // Exclude 2px feathered silhouette transition ring around zoomed fg
                        const bool near_char =
                            (zxi >= (int)fgcx0 - 2 && zxi < (int)fgcx1 + 2 &&
                             zyi >= (int)fgcy0 - 2 && zyi < (int)fgcy1 + 2);
                        if (!near_char &&
                            out_cpu[i * 4 + 0] > 195 &&
                            out_cpu[i * 4 + 1] < 60 &&
                            out_cpu[i * 4 + 2] < 60) {
                            fg14_bg_leaks++;
                        }
                        if (out_cpu[i * 4 + 0] != old_cpu[i * 4 + 0] ||
                            out_cpu[i * 4 + 1] != old_cpu[i * 4 + 1]) {
                            fg14_bg_changed++;
                        }
                    }
                }
            }
            printf("  [v0.8 Coupled x10 Extrapolation 30->300 FPS (%.3f ms/subframe)] steady_residual=%.5f deg | stop_overshoot=%.5f deg | reversal_latency=%.3f ms (<=1 subframe) | max_rev_err=%.5f deg | ctx_ring_err=%.5f deg ctx_mouse_err=%.5f deg | GPU residual+fg_lock=%.3f ms interior_mismatches=%zu/%zu bg_leaks=%zu bg_changed=%zu\n",
                   subframe_ms, max_steady_deg, stop_overshoot_deg,
                   reversal_latency_ms, max_rev_err_deg,
                   ctx_ring_err_deg, ctx_mouse_err_deg,
                   residual_gpu_ms, fg14_interior_mismatches,
                   fg14_interior_pixels, fg14_bg_leaks, fg14_bg_changed);
            if (fg14_interior_mismatches != 0 || fg14_bg_leaks != 0 ||
                fg14_interior_pixels < 50000 || fg14_bg_changed < 10000) {
                fprintf(stderr, "FAIL: v0.8 GPU residual fg-lock check failed (mis=%zu leaks=%zu changed=%zu)\n",
                        fg14_interior_mismatches, fg14_bg_leaks, fg14_bg_changed);
                return 17;
            }
            (void)steady_zoom_max;
        }

        // --- Test 15 (v0.8): Auto Foreground-Lock Depth Detection in MV Estimator ---
        {
            const float near15 = 0.1f, far15 = 100.0f;
            const float est_fov15 = 65.0f * (float)M_PI / 180.0f;
            const float est_aspect15 = (float)W / (float)H;
            float *mv15_cpu = malloc((size_t)W * H * 2 * sizeof(float));
            float *md15_cpu = malloc((size_t)W * H * sizeof(float));
            if (!mv15_cpu || !md15_cpu) {
                fprintf(stderr, "FAIL: Test 15 allocation\n");
                return 18;
            }
            MTLTextureDescriptor *mv15_desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float
                                                                   width:W height:H mipmapped:NO];
            mv15_desc.usage = MTLTextureUsageShaderRead;
            mv15_desc.storageMode = MTLStorageModeShared;
            id<MTLTexture> tex_mv15 = [device newTextureWithDescriptor:mv15_desc];
            id<MTLTexture> tex_md15 = [device newTextureWithDescriptor:depth_desc];
            if (!tex_mv15 || !tex_md15) {
                fprintf(stderr, "FAIL: Test 15 texture allocation\n");
                return 18;
            }
            const float scale_x15 = 1.0f / (float)W;
            const float scale_y15 = 1.0f / (float)H;

            // Scene A: 3rd-person central character at z=2.0 m over z=20.0 m background.
            render_mv_scene(mv15_cpu, md15_cpu, W, H,
                            1.5f * (float)M_PI / 180.0f,
                            -0.5f * (float)M_PI / 180.0f,
                            est_fov15, est_aspect15, true, 2.0f, 20.0f,
                            near15, far15);
            [tex_mv15 replaceRegion:region mipmapLevel:0
                          withBytes:mv15_cpu bytesPerRow:W * 8];
            [tex_md15 replaceRegion:region mipmapLevel:0
                          withBytes:md15_cpu bytesPerRow:W * 4];
            float yawA = 0.0f, pitchA = 0.0f;
            id<MTLCommandBuffer> cb15A = [queue commandBuffer];
            if (!metal_reflex_measure_camera_from_mv(
                    ctx, (__bridge void *)cb15A, (__bridge void *)tex_mv15,
                    (__bridge void *)tex_md15, W, H, scale_x15, scale_y15,
                    est_fov15, est_aspect15, true, &yawA, &pitchA)) {
                fprintf(stderr, "FAIL: Test 15 Scene A MV estimator\n");
                return 18;
            }
            const float cutA = metal_reflex_get_suggested_fg_lock_depth(
                ctx, near15, far15, true);
            MetalReflexStats st15A;
            metal_reflex_get_stats(ctx, &st15A);

            // Scene B: uniform background at z=20.0 m (no central character).
            render_mv_scene(mv15_cpu, md15_cpu, W, H,
                            1.5f * (float)M_PI / 180.0f,
                            -0.5f * (float)M_PI / 180.0f,
                            est_fov15, est_aspect15, false, 2.0f, 20.0f,
                            near15, far15);
            [tex_mv15 replaceRegion:region mipmapLevel:0
                          withBytes:mv15_cpu bytesPerRow:W * 8];
            [tex_md15 replaceRegion:region mipmapLevel:0
                          withBytes:md15_cpu bytesPerRow:W * 4];
            float yawB = 0.0f, pitchB = 0.0f;
            id<MTLCommandBuffer> cb15B = [queue commandBuffer];
            if (!metal_reflex_measure_camera_from_mv(
                    ctx, (__bridge void *)cb15B, (__bridge void *)tex_mv15,
                    (__bridge void *)tex_md15, W, H, scale_x15, scale_y15,
                    est_fov15, est_aspect15, true, &yawB, &pitchB)) {
                fprintf(stderr, "FAIL: Test 15 Scene B MV estimator\n");
                return 18;
            }
            const float cutB = metal_reflex_get_suggested_fg_lock_depth(
                ctx, near15, far15, true);
            MetalReflexStats st15B;
            metal_reflex_get_stats(ctx, &st15B);

            printf("  [v0.8 Auto FG-Lock Depth Detection] Scene A (char z=2.0 m / bg z=20.0 m): cutoff=%.4f m (need 2.1..3.5 m) suggested_ndc=%.6f depth_m=%.4f | Scene B (uniform bg z=20.0 m): cutoff=%.4f m (need 0.0) suggested_ndc=%.6f depth_m=%.4f\n",
                   cutA, st15A.suggested_fg_lock_ndc, st15A.suggested_fg_lock_depth_m,
                   cutB, st15B.suggested_fg_lock_ndc, st15B.suggested_fg_lock_depth_m);
            if (!(cutA >= 2.1f && cutA <= 3.5f) ||
                fabsf(st15A.suggested_fg_lock_depth_m - cutA) > 1e-5f ||
                !(st15A.suggested_fg_lock_ndc > 0.0f)) {
                fprintf(stderr, "FAIL: Test 15 Scene A cutoff %.4f m out of [2.1, 3.5]\n", cutA);
                return 18;
            }
            if (cutB != 0.0f || st15B.suggested_fg_lock_depth_m != 0.0f ||
                st15B.suggested_fg_lock_ndc != 0.0f) {
                fprintf(stderr, "FAIL: Test 15 Scene B expected 0.0 m, got %.4f m\n", cutB);
                return 18;
            }
            tex_mv15 = nil;
            tex_md15 = nil;
            free(mv15_cpu);
            free(md15_cpu);
        }

        // --- Test 16 (v0.9): End-to-End observe_mv_async -> auto_foreground_lock Zero-Shake Warp ---
        {
            const float near16 = 0.1f, far16 = 100.0f;
            const float fov16 = 65.0f * (float)M_PI / 180.0f;
            const float aspect16 = (float)W / (float)H;
            const float yaw16 = 1.5f * (float)M_PI / 180.0f;
            const float pitch16 = -0.5f * (float)M_PI / 180.0f;
            float *mv16_cpu = malloc((size_t)W * H * 2 * sizeof(float));
            float *md16_cpu = malloc((size_t)W * H * sizeof(float));
            if (!mv16_cpu || !md16_cpu) {
                fprintf(stderr, "FAIL: Test 16 allocation\n");
                return 19;
            }
            MTLTextureDescriptor *mv16_desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float
                                                                   width:W height:H mipmapped:NO];
            mv16_desc.usage = MTLTextureUsageShaderRead;
            mv16_desc.storageMode = MTLStorageModeShared;
            id<MTLTexture> tex_mv16 = [device newTextureWithDescriptor:mv16_desc];
            id<MTLTexture> tex_md16 = [device newTextureWithDescriptor:depth_desc];
            if (!tex_mv16 || !tex_md16) {
                fprintf(stderr, "FAIL: Test 16 texture allocation\n");
                return 19;
            }
            const float scale_x16 = 1.0f / (float)W;
            const float scale_y16 = 1.0f / (float)H;

            // Scene A: central character at z=2.0 m over rotating z=20.0 m background.
            render_mv_scene(mv16_cpu, md16_cpu, W, H, yaw16, pitch16,
                            fov16, aspect16, true, 2.0f, 20.0f, near16, far16);
            render_panorama(old_cpu, W, H, 0.0f, 0.0f, fov16);
            render_panorama(gt_cpu, W, H, yaw16, pitch16, fov16);
            for (uint32_t y = 0; y < H; ++y) {
                const float cur_v = ((float)y + 0.5f) / (float)H;
                for (uint32_t x = 0; x < W; ++x) {
                    const float cur_u = ((float)x + 0.5f) / (float)W;
                    const bool in_char = (cur_u >= 0.40f && cur_u <= 0.60f &&
                                          cur_v >= 0.35f && cur_v <= 0.80f);
                    if (!in_char) continue;
                    const size_t i = (size_t)y * W + x;
                    const uint8_t r = (uint8_t)(210 + ((x + y) & 15));
                    old_cpu[i * 4 + 0] = r; old_cpu[i * 4 + 1] = 40; old_cpu[i * 4 + 2] = 35; old_cpu[i * 4 + 3] = 255;
                    gt_cpu[i * 4 + 0] = r;  gt_cpu[i * 4 + 1] = 40;  gt_cpu[i * 4 + 2] = 35;  gt_cpu[i * 4 + 3] = 255;
                }
            }
            [tex_mv16 replaceRegion:region mipmapLevel:0 withBytes:mv16_cpu bytesPerRow:W * 8];
            [tex_md16 replaceRegion:region mipmapLevel:0 withBytes:md16_cpu bytesPerRow:W * 4];
            [tex_depth replaceRegion:region mipmapLevel:0 withBytes:md16_cpu bytesPerRow:W * 4];
            [tex_in replaceRegion:region mipmapLevel:0 withBytes:old_cpu bytesPerRow:W * 4];

            // Observe camera motion from GPU motion vectors (also publishes the
            // automatic foreground-lock cutoff suggestion into the context).
            float yawM = 0.0f, pitchM = 0.0f;
            id<MTLCommandBuffer> cb16m = [queue commandBuffer];
            if (!metal_reflex_measure_camera_from_mv(
                    ctx, (__bridge void *)cb16m, (__bridge void *)tex_mv16,
                    (__bridge void *)tex_md16, W, H, scale_x16, scale_y16,
                    fov16, aspect16, true, &yawM, &pitchM)) {
                fprintf(stderr, "FAIL: Test 16 MV estimator\n");
                return 19;
            }
            MetalReflexStats st16;
            metal_reflex_get_stats(ctx, &st16);
            const float auto_cut16 = st16.suggested_fg_lock_depth_m;

            // Zero manual depth tuning: only auto_foreground_lock = true.
            MetalReflexWarpParams wp16;
            memset(&wp16, 0, sizeof(wp16));
            wp16.width = W;
            wp16.height = H;
            wp16.delta_yaw_rad = yaw16;
            wp16.delta_pitch_rad = pitch16;
            wp16.fov_y_rad = fov16;
            wp16.aspect = aspect16;
            wp16.depth_reversed_z = true;
            wp16.near_plane = near16;
            wp16.far_plane = far16;
            wp16.foreground_lock_depth_m = 0.0f;
            wp16.auto_foreground_lock = true;
            id<MTLCommandBuffer> cb16 = [queue commandBuffer];
            if (!metal_reflex_encode_frame_warp_ex(ctx, (__bridge void *)cb16,
                    (__bridge void *)tex_in, (__bridge void *)tex_depth, NULL,
                    (__bridge void *)tex_out, &wp16)) {
                fprintf(stderr, "FAIL: Test 16 auto foreground-lock warp encode\n");
                return 19;
            }
            [cb16 commit];
            [cb16 waitUntilCompleted];
            const double auto_gpu_ms = (cb16.GPUEndTime - cb16.GPUStartTime) * 1000.0;
            [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];

            size_t fg16_mismatches = 0, fg16_interior_pixels = 0;
            size_t bg16_leaks = 0, bg16_cnt = 0;
            double bg16_mse = 0.0;
            for (uint32_t y = 48; y < H - 48; ++y) {
                const float cur_v = ((float)y + 0.5f) / (float)H;
                for (uint32_t x = 48; x < W - 48; ++x) {
                    const float cur_u = ((float)x + 0.5f) / (float)W;
                    const size_t i = (size_t)y * W + x;
                    const bool in_char = (cur_u >= 0.40f && cur_u <= 0.60f &&
                                          cur_v >= 0.35f && cur_v <= 0.80f);
                    if (in_char) {
                        const float cur_u0 = ((float)(x - 2) + 0.5f) / (float)W;
                        const float cur_u1 = ((float)(x + 3) + 0.5f) / (float)W;
                        const float cur_v0 = ((float)(y - 2) + 0.5f) / (float)H;
                        const float cur_v1 = ((float)(y + 3) + 0.5f) / (float)H;
                        const bool interior = (cur_u0 >= 0.40f && cur_u1 <= 0.60f &&
                                               cur_v0 >= 0.35f && cur_v1 <= 0.80f);
                        if (!interior) continue;
                        fg16_interior_pixels++;
                        for (int c = 0; c < 3; ++c) {
                            if (abs((int)out_cpu[i * 4 + c] -
                                    (int)old_cpu[i * 4 + c]) > 1) {
                                fg16_mismatches++;
                                break;
                            }
                        }
                    } else {
                        if (out_cpu[i * 4 + 0] > 195 && out_cpu[i * 4 + 1] < 60 &&
                            out_cpu[i * 4 + 2] < 60) {
                            bg16_leaks++;
                        }
                        const float u16 = ((float)x + 0.5f) / (float)W;
                        const float v16 = ((float)y + 0.5f) / (float)H;
                        const bool far_from_char =
                            (u16 + 0.08f < 0.40f || u16 > 0.68f ||
                             v16 + 0.05f < 0.35f || v16 > 0.88f);
                        if (far_from_char) {
                            for (int c = 0; c < 3; ++c) {
                                const double d = (double)out_cpu[i * 4 + c] -
                                                 (double)gt_cpu[i * 4 + c];
                                bg16_mse += d * d;
                                bg16_cnt++;
                            }
                        }
                    }
                }
            }
            const double bg16_psnr = bg16_cnt
                ? 10.0 * log10((255.0 * 255.0) / (bg16_mse / (double)bg16_cnt))
                : 99.0;
            printf("  [v0.9 Auto Foreground-Lock Zero-Shake Warp @ 1080p] auto_cutoff=%.4f m | gpu=%.3f ms | fg_interior_mismatches=%zu/%zu | bg_char_leaks=%zu | bg_PSNR=%.2f dB\n",
                   auto_cut16, auto_gpu_ms, fg16_mismatches,
                   fg16_interior_pixels, bg16_leaks, bg16_psnr);
            if (!(auto_cut16 >= 2.1f && auto_cut16 <= 3.5f) ||
                fg16_mismatches != 0 || fg16_interior_pixels < 50000 ||
                bg16_leaks != 0 || !(bg16_psnr > 44.0)) {
                fprintf(stderr, "FAIL: v0.9 auto foreground-lock warp failed (cut=%.4f mis=%zu/%zu leaks=%zu psnr=%.2f)\n",
                        auto_cut16, fg16_mismatches, fg16_interior_pixels,
                        bg16_leaks, bg16_psnr);
                return 19;
            }
            tex_mv16 = nil;
            tex_md16 = nil;
            free(mv16_cpu);
            free(md16_cpu);
        }

        // --- Test 17 (v1.0): 3rd-Person Continuous Sloped Road + Anchored Character ---
        {
            const float near17 = 0.1f, far17 = 100.0f;
            const float fov17 = 65.0f * (float)M_PI / 180.0f;
            const float aspect17 = (float)W / (float)H;
            const float yaw17 = 1.5f * (float)M_PI / 180.0f;
            const float pitch17 = 0.0f;
            const float fg_cut17 = 4.0f;
            const float plane_b17 = 0.05f;
            const float tan_y17 = tanf(fov17 * 0.5f);
            const float plane_a17 = 1.8f * (tan_y17 - plane_b17);
            const float char_z17 = 2.4f;
            const uint32_t cx0_17 = (uint32_t)((double)W * 0.42);
            const uint32_t cx1_17 = (uint32_t)((double)W * 0.58);
            const uint32_t cy0_17 = (uint32_t)((double)H * 0.37);
            const uint32_t cy1_17 = (uint32_t)((double)H * 0.79);

            float *mv17_cpu = malloc((size_t)W * H * 2 * sizeof(float));
            float *md17_cpu = malloc((size_t)W * H * sizeof(float));
            if (!mv17_cpu || !md17_cpu) {
                fprintf(stderr, "FAIL: Test 17 allocation\n");
                return 20;
            }
            MTLTextureDescriptor *mv17_desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float
                                                                   width:W height:H mipmapped:NO];
            mv17_desc.usage = MTLTextureUsageShaderRead;
            mv17_desc.storageMode = MTLStorageModeShared;
            id<MTLTexture> tex_mv17 = [device newTextureWithDescriptor:mv17_desc];
            if (!tex_mv17) {
                fprintf(stderr, "FAIL: Test 17 MV texture allocation\n");
                return 20;
            }

            // Old frame (camera yaw 0) with depth + exact rotational MVs, and the
            // analytically rotated ground truth frame (camera yaw = 1.5 deg).
            render_road_scene(old_cpu, md17_cpu, mv17_cpu, W, H,
                              0.0f, 0.0f, fov17, near17, far17,
                              plane_a17, plane_b17, char_z17,
                              cx0_17, cx1_17, cy0_17, cy1_17, yaw17);
            render_road_scene(gt_cpu, NULL, NULL, W, H,
                              yaw17, pitch17, fov17, near17, far17,
                              plane_a17, plane_b17, char_z17,
                              cx0_17, cx1_17, cy0_17, cy1_17, 0.0f);
            [tex_in replaceRegion:region mipmapLevel:0 withBytes:old_cpu bytesPerRow:W * 4];
            [tex_depth replaceRegion:region mipmapLevel:0 withBytes:md17_cpu bytesPerRow:W * 4];
            [tex_mv17 replaceRegion:region mipmapLevel:0 withBytes:mv17_cpu bytesPerRow:W * 8];

            MetalReflexWarpParams wp17;
            memset(&wp17, 0, sizeof(wp17));
            wp17.width = W;
            wp17.height = H;
            wp17.delta_yaw_rad = yaw17;
            wp17.delta_pitch_rad = pitch17;
            wp17.fov_y_rad = fov17;
            wp17.aspect = aspect17;
            wp17.depth_reversed_z = true;
            wp17.near_plane = near17;
            wp17.far_plane = far17;
            wp17.foreground_lock_depth_m = fg_cut17;
            wp17.auto_foreground_lock = false;
            wp17.mv_scale_x = 1.0f / (float)W;
            wp17.mv_scale_y = 1.0f / (float)H;
            wp17.fg_static_mv_max_px = 0.0f; // host auto-derive from rotation

            // 1) Depth-only baseline (mv_in = NULL): cuts the road at z = 4 m.
            id<MTLCommandBuffer> cb17d = [queue commandBuffer];
            if (!metal_reflex_encode_frame_warp_ex(ctx, (__bridge void *)cb17d,
                    (__bridge void *)tex_in, (__bridge void *)tex_depth, NULL,
                    (__bridge void *)tex_out, &wp17)) {
                fprintf(stderr, "FAIL: Test 17 depth-only warp encode\n");
                return 20;
            }
            [cb17d commit];
            [cb17d waitUntilCompleted];
            [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
            size_t band_samples17 = 0;
            const double depth_only_band_psnr = road_band_psnr(
                out_cpu, gt_cpu, W, H, yaw17, fov17,
                plane_a17, plane_b17, cx0_17, cx1_17, cy0_17, cy1_17,
                &band_samples17);

            // 2) MV+Depth character-only lock: 2 warmups + 5 timed dispatches.
            double mv_times[5] = { 0.0 };
            for (int iter = 0; iter < 7; ++iter) {
                id<MTLCommandBuffer> cb17 = [queue commandBuffer];
                if (!metal_reflex_encode_frame_warp_mv(ctx, (__bridge void *)cb17,
                        (__bridge void *)tex_in, (__bridge void *)tex_depth,
                        (__bridge void *)tex_mv17, NULL,
                        (__bridge void *)tex_out, &wp17)) {
                    fprintf(stderr, "FAIL: Test 17 MV+Depth warp encode\n");
                    return 20;
                }
                [cb17 commit];
                [cb17 waitUntilCompleted];
                if (iter >= 2) {
                    mv_times[iter - 2] =
                        (cb17.GPUEndTime - cb17.GPUStartTime) * 1000.0;
                }
            }
            const double mv17_gpu_median = median_double(mv_times, 5);
            double mv17_gpu_max = mv_times[0];
            for (int i = 1; i < 5; ++i) {
                if (mv_times[i] > mv17_gpu_max) mv17_gpu_max = mv_times[i];
            }
            [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
            const double mv_band_psnr = road_band_psnr(
                out_cpu, gt_cpu, W, H, yaw17, fov17,
                plane_a17, plane_b17, cx0_17, cx1_17, cy0_17, cy1_17, NULL);

            size_t char17_mismatches = 0, char17_interior_pixels = 0;
            size_t char17_leaks = 0;
            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    const size_t i = (size_t)y * W + x;
                    const bool in_char = (x >= cx0_17 && x < cx1_17 &&
                                          y >= cy0_17 && y < cy1_17);
                    if (in_char) {
                        const bool interior = (x >= cx0_17 + 3 && x + 3 < cx1_17 &&
                                               y >= cy0_17 + 3 && y + 3 < cy1_17);
                        if (!interior) continue;
                        char17_interior_pixels++;
                        for (int c = 0; c < 3; ++c) {
                            if (abs((int)out_cpu[i * 4 + c] -
                                    (int)old_cpu[i * 4 + c]) > 1) {
                                char17_mismatches++;
                                break;
                            }
                        }
                    } else if (out_cpu[i * 4 + 0] > 195 &&
                               out_cpu[i * 4 + 1] < 60 &&
                               out_cpu[i * 4 + 2] < 60) {
                        char17_leaks++;
                    }
                }
            }
            printf("  [v1.0 MV+Depth Character-Only Lock: 3rd-Person Sloped Road @ 1080p] gpu_median=%.3f ms (max=%.3f ms) | depth_only_road_PSNR=%.2f dB -> mv_depth_road_PSNR=%.2f dB (band_px=%zu) | char_interior_mismatches=%zu/%zu | char_to_bg_leaks=%zu\n",
                   mv17_gpu_median, mv17_gpu_max, depth_only_band_psnr,
                   mv_band_psnr, band_samples17 / 3, char17_mismatches,
                   char17_interior_pixels, char17_leaks);
            if (char17_mismatches != 0 || char17_leaks != 0 ||
                !(mv_band_psnr >= 48.0) || char17_interior_pixels < 50000 ||
                band_samples17 / 3 < 50000 || !(mv17_gpu_median <= 0.35) ||
                !(depth_only_band_psnr < mv_band_psnr - 3.0)) {
                fprintf(stderr, "FAIL: v1.0 MV+Depth character-only lock failed (gpu=%.3f ms depth_psnr=%.2f mv_psnr=%.2f char_mis=%zu/%zu leaks=%zu band_px=%zu)\n",
                        mv17_gpu_median, depth_only_band_psnr, mv_band_psnr,
                        char17_mismatches, char17_interior_pixels, char17_leaks,
                        band_samples17 / 3);
                return 20;
            }

            // Idle overscan release check: active calibrated motion raises the
            // steady overscan envelope, then zero input releases it smoothly to
            // <= 1.0005x within 1.0 s.
            MetalReflexConfig ocfg = {
                .max_frames_in_flight = 1,
                .safety_margin_ms = 0.75,
                .ema_alpha = 0.25,
                .enable_frame_warp = false,
                .target_fps = 0.0,
            };
            MetalReflexContext *octx = metal_reflex_create((__bridge void *)device, &ocfg);
            if (!octx) {
                fprintf(stderr, "FAIL: v1.0 idle overscan context create\n");
                return 20;
            }
            for (int i = 0; i < 20; ++i) {
                metal_reflex_feed_camera_observation(
                    octx, 1.0f, 0.0f, 0.036f, 0.0f, 0.02);
            }
            const double odt = 1.0 / 120.0;
            double ot = 0.0;
            float peak_zoom17 = 1.0f;
            MetalReflexWarpParams owp17;
            memset(&owp17, 0, sizeof(owp17));
            for (int s = 0; s < 300; ++s) {
                ot += odt;
                metal_reflex_record_live_input(octx, 1.0f, 0.0f, ot);
                if (!metal_reflex_compute_lead_warp(octx, 1, ot, W, H,
                                                    fov17, aspect17, &owp17)) {
                    fprintf(stderr, "FAIL: v1.0 idle overscan active warp\n");
                    metal_reflex_destroy(octx);
                    return 20;
                }
                if (owp17.overscan_zoom > peak_zoom17) {
                    peak_zoom17 = owp17.overscan_zoom;
                }
            }
            metal_reflex_record_live_input(octx, 0.0f, 0.0f, ot);
            float prev_zoom17 = owp17.overscan_zoom;
            float release_zoom17 = prev_zoom17;
            bool release_monotonic = true;
            for (int s = 0; s < 120; ++s) {
                ot += odt;
                metal_reflex_record_live_input(octx, 0.0f, 0.0f, ot);
                if (!metal_reflex_compute_lead_warp(octx, 1, ot, W, H,
                                                    fov17, aspect17, &owp17)) {
                    fprintf(stderr, "FAIL: v1.0 idle overscan release warp\n");
                    metal_reflex_destroy(octx);
                    return 20;
                }
                if (owp17.overscan_zoom > prev_zoom17 + 1e-6f) {
                    release_monotonic = false;
                }
                prev_zoom17 = owp17.overscan_zoom;
                release_zoom17 = owp17.overscan_zoom;
            }
            MetalReflexStats ost17;
            metal_reflex_get_stats(octx, &ost17);
            printf("  [v1.0 Idle Overscan Release] peak=%.4fx -> after 1.0 s idle=%.4fx (stats=%.4fx) | monotonic=%d\n",
                   peak_zoom17, release_zoom17,
                   (double)ost17.current_overscan_zoom, release_monotonic ? 1 : 0);
            if (!(peak_zoom17 > 1.03f) || !(release_zoom17 <= 1.0005f) ||
                !(ost17.current_overscan_zoom <= 1.0005f) ||
                !release_monotonic) {
                fprintf(stderr, "FAIL: v1.0 idle overscan release failed (peak=%.4f final=%.4f stats=%.4f mono=%d)\n",
                        peak_zoom17, release_zoom17,
                        (double)ost17.current_overscan_zoom,
                        release_monotonic ? 1 : 0);
                metal_reflex_destroy(octx);
                return 20;
            }
            metal_reflex_destroy(octx);

            tex_mv17 = nil;
            free(mv17_cpu);
            free(md17_cpu);
        }


        // --- Test 18 (v1.2): 3rd-Person High-Speed Driving Scene (Car Lock + Sloped Road + Oncoming Traffic) ---
        {
            const float near18 = 0.1f, far18 = 1000.0f;
            const float fov18 = 65.0f * (float)M_PI / 180.0f;
            const float aspect18 = (float)W / (float)H;
            const float yaw18 = 2.0f * (float)M_PI / 180.0f;
            const float fg_cut18 = 4.0f;
            const float plane_b18 = 0.05f;
            const float tan_y18 = tanf(fov18 * 0.5f);
            const float plane_a18 = 1.8f * (tan_y18 - plane_b18);
            const float player_z18 = 2.6f;
            const uint32_t cx0_18 = (uint32_t)((double)W * 0.38);
            const uint32_t cx1_18 = (uint32_t)((double)W * 0.62);
            const uint32_t cy0_18 = (uint32_t)((double)H * 0.56);
            const uint32_t cy1_18 = (uint32_t)((double)H * 0.92);

            float *mv18_cpu = malloc((size_t)W * H * 2 * sizeof(float));
            float *md18_cpu = malloc((size_t)W * H * sizeof(float));
            if (!mv18_cpu || !md18_cpu) {
                fprintf(stderr, "FAIL: Test 18 allocation\n");
                return 21;
            }
            MTLTextureDescriptor *mv18_desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float
                                                                   width:W height:H mipmapped:NO];
            mv18_desc.usage = MTLTextureUsageShaderRead;
            mv18_desc.storageMode = MTLStorageModeShared;
            id<MTLTexture> tex_mv18 = [device newTextureWithDescriptor:mv18_desc];
            if (!tex_mv18) {
                fprintf(stderr, "FAIL: Test 18 MV texture allocation\n");
                return 21;
            }

            // Old frame (camera yaw 0) with depth + near-band MVs; ground truth
            // at late-latch yaw +2.0 deg. The player vehicle is screen-anchored
            // identically in both frames.
            render_driving_scene(old_cpu, md18_cpu, mv18_cpu, W, H,
                                 0.0f, fov18, near18, far18,
                                 plane_a18, plane_b18,
                                 cx0_18, cx1_18, cy0_18, cy1_18, player_z18);
            render_driving_scene(gt_cpu, NULL, NULL, W, H,
                                 yaw18, fov18, near18, far18,
                                 plane_a18, plane_b18,
                                 cx0_18, cx1_18, cy0_18, cy1_18, player_z18);
            [tex_in replaceRegion:region mipmapLevel:0 withBytes:old_cpu bytesPerRow:W * 4];
            [tex_depth replaceRegion:region mipmapLevel:0 withBytes:md18_cpu bytesPerRow:W * 4];
            [tex_mv18 replaceRegion:region mipmapLevel:0 withBytes:mv18_cpu bytesPerRow:W * 8];

            MetalReflexWarpParams wp18;
            memset(&wp18, 0, sizeof(wp18));
            wp18.width = W;
            wp18.height = H;
            wp18.delta_yaw_rad = yaw18;
            wp18.delta_pitch_rad = 0.0f;
            wp18.fov_y_rad = fov18;
            wp18.aspect = aspect18;
            wp18.depth_reversed_z = true;
            wp18.near_plane = near18;
            wp18.far_plane = far18;
            wp18.foreground_lock_depth_m = fg_cut18;
            wp18.auto_foreground_lock = false;
            wp18.mv_scale_x = 1.0f / (float)W;
            wp18.mv_scale_y = 1.0f / (float)H;
            wp18.fg_static_mv_max_px = 0.0f;

            // 1) Depth-only baseline (no MV): freezes the whole near band
            // (road + oncoming traffic) at its depth cutoff.
            id<MTLCommandBuffer> cb18d = [queue commandBuffer];
            if (!metal_reflex_encode_frame_warp_ex(ctx, (__bridge void *)cb18d,
                    (__bridge void *)tex_in, (__bridge void *)tex_depth, NULL,
                    (__bridge void *)tex_out, &wp18)) {
                fprintf(stderr, "FAIL: Test 18 depth-only warp encode\n");
                return 21;
            }
            [cb18d commit];
            [cb18d waitUntilCompleted];
            [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
            size_t drive_depth_samples = 0;
            const double drive_depth_psnr = driving_near_band_psnr(
                out_cpu, gt_cpu, W, H, yaw18, fov18,
                plane_a18, plane_b18, cx0_18, cx1_18, cy0_18, cy1_18,
                &drive_depth_samples);

            // 2) MV+Depth character-only lock: 2 warmups + 5 timed dispatches.
            double drive_times[5] = { 0.0 };
            for (int iter = 0; iter < 7; ++iter) {
                id<MTLCommandBuffer> cb18 = [queue commandBuffer];
                if (!metal_reflex_encode_frame_warp_mv(ctx, (__bridge void *)cb18,
                        (__bridge void *)tex_in, (__bridge void *)tex_depth,
                        (__bridge void *)tex_mv18, NULL,
                        (__bridge void *)tex_out, &wp18)) {
                    fprintf(stderr, "FAIL: Test 18 MV+Depth warp encode\n");
                    return 21;
                }
                [cb18 commit];
                [cb18 waitUntilCompleted];
                if (iter >= 2) {
                    drive_times[iter - 2] =
                        (cb18.GPUEndTime - cb18.GPUStartTime) * 1000.0;
                }
            }
            const double drive_gpu_median = median_double(drive_times, 5);
            double drive_gpu_max = drive_times[0];
            for (int i = 1; i < 5; ++i) {
                if (drive_times[i] > drive_gpu_max) drive_gpu_max = drive_times[i];
            }
            [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
            size_t drive_mv_samples = 0;
            const double drive_mv_psnr = driving_near_band_psnr(
                out_cpu, gt_cpu, W, H, yaw18, fov18,
                plane_a18, plane_b18, cx0_18, cx1_18, cy0_18, cy1_18,
                &drive_mv_samples);

            size_t car18_mismatches = 0, car18_interior_pixels = 0;
            size_t car18_leaks = 0;
            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    const size_t i = (size_t)y * W + x;
                    const bool in_car = (x >= cx0_18 && x < cx1_18 &&
                                         y >= cy0_18 && y < cy1_18);
                    if (in_car) {
                        const bool interior = (x >= cx0_18 + 3 && x + 3 < cx1_18 &&
                                               y >= cy0_18 + 3 && y + 3 < cy1_18);
                        if (!interior) continue;
                        car18_interior_pixels++;
                        for (int c = 0; c < 3; ++c) {
                            if (abs((int)out_cpu[i * 4 + c] -
                                    (int)old_cpu[i * 4 + c]) > 1) {
                                car18_mismatches++;
                                break;
                            }
                        }
                    } else if (out_cpu[i * 4 + 0] > 195 &&
                               out_cpu[i * 4 + 1] < 60 &&
                               out_cpu[i * 4 + 2] < 60) {
                        car18_leaks++;
                    }
                }
            }
            printf("  [v1.2 MV+Depth Driving Scene: Car Lock + Sloped Road + Oncoming Traffic @ 1080p] gpu_median=%.3f ms (max=%.3f ms) | depth_only_near_PSNR=%.2f dB -> mv_depth_near_PSNR=%.2f dB (near_px=%zu) | player_interior_mismatches=%zu/%zu | player_to_bg_leaks=%zu\n",
                   drive_gpu_median, drive_gpu_max, drive_depth_psnr,
                   drive_mv_psnr, drive_mv_samples / 3, car18_mismatches,
                   car18_interior_pixels, car18_leaks);
            if (car18_mismatches != 0 || car18_leaks != 0 ||
                !(drive_mv_psnr >= 52.0) || car18_interior_pixels < 50000 ||
                drive_mv_samples / 3 < 50000 || !(drive_gpu_median <= 0.25) ||
                !(drive_depth_psnr < 25.0)) {
                fprintf(stderr, "FAIL: v1.2 MV+Depth driving scene failed (gpu=%.3f ms depth_psnr=%.2f mv_psnr=%.2f car_mis=%zu/%zu leaks=%zu near_px=%zu)\n",
                        drive_gpu_median, drive_depth_psnr, drive_mv_psnr,
                        car18_mismatches, car18_interior_pixels, car18_leaks,
                        drive_mv_samples / 3);
                return 21;
            }
            tex_mv18 = nil;
            free(mv18_cpu);
            free(md18_cpu);
        }

        // --- Test 19 (v1.3): Online Nonlinear Gamepad Curve Calibration (gamma=2.0, dz=0.10) ---
        {
            MetalReflexConfig ncfg = {
                .max_frames_in_flight = 1,
                .safety_margin_ms = 0.75,
                .ema_alpha = 0.25,
                .enable_frame_warp = false,
                .target_fps = 0.0,
            };
            MetalReflexContext *nctx =
                metal_reflex_create((__bridge void *)device, &ncfg);
            if (!nctx) {
                fprintf(stderr, "FAIL: Test 19 context create\n");
                return 22;
            }
            const float true_dz19 = 0.10f;
            const float true_gamma19 = 2.0f;
            const float true_gain19 = -3.0f;
            const float defs19[4] = { 0.30f, 0.50f, 0.75f, 0.95f };
            const double dt19 = 1.0 / 30.0;
            double lin_sum_ox = 0.0, lin_sum_xx = 0.0;
            for (int f = 0; f < 24; ++f) {
                const float x = defs19[f % 4];
                const double u = fmax(0.0, ((double)x - (double)true_dz19) /
                                            (1.0 - (double)true_dz19));
                const double true_omega = (double)true_gain19 * pow(u, (double)true_gamma19);
                lin_sum_ox += true_omega * (double)x;
                lin_sum_xx += (double)x * (double)x;
                const float measured_yaw = (float)(true_omega * dt19);
                metal_reflex_feed_camera_observation(
                    nctx, x, 0.0f, measured_yaw, 0.0f, dt19);
            }
            MetalReflexStats nst19;
            metal_reflex_get_stats(nctx, &nst19);
            const double lin_gain19 = lin_sum_ox / lin_sum_xx;
            const float pts19[3] = { 0.35f, 0.65f, 0.95f };
            double nonlin_err19[3] = { 0.0, 0.0, 0.0 };
            double lin_err19[3] = { 0.0, 0.0, 0.0 };
            bool velocity_ok19 = true;
            for (int p = 0; p < 3; ++p) {
                const double x = (double)pts19[p];
                const double u = fmax(0.0, (x - (double)true_dz19) /
                                            (1.0 - (double)true_dz19));
                const double true_omega = (double)true_gain19 * pow(u, (double)true_gamma19);
                const double shaped = shape_stick_ref(
                    x, (double)nst19.learned_stick_deadzone,
                    (double)nst19.learned_stick_gamma);
                const double pred_omega = (double)nst19.learned_gain_yaw * shaped;
                nonlin_err19[p] = fabs(pred_omega - true_omega) / fabs(true_omega);
                lin_err19[p] = fabs(lin_gain19 * x - true_omega) / fabs(true_omega);
                if (!(nonlin_err19[p] < 0.08)) velocity_ok19 = false;
            }

            // End-to-end consistency: continuous and extrapolation residual
            // warps must integrate the same learned nonlinear stick curve.
            double max_cont_err19 = 0.0;
            double max_extrap_err19 = 0.0;
            const float max_warp19 = 3.5f * (float)M_PI / 180.0f;
            const float max_res19 = 2.0f * (float)M_PI / 180.0f;
            const double conf19 = (double)nst19.camera_gain_confidence;
            for (int p = 0; p < 3; ++p) {
                const double base_t = 10.0 + 5.0 * (double)p;
                const float x = pts19[p];
                metal_reflex_record_live_input(nctx, x, 0.0f, base_t);
                metal_reflex_record_live_input(nctx, x, 0.0f, base_t + 0.01);
                const double shaped = shape_stick_ref(
                    (double)x, (double)nst19.learned_stick_deadzone,
                    (double)nst19.learned_stick_gamma);
                const double live_yaw =
                    (double)nst19.learned_gain_yaw * shaped * 0.01 * conf19;
                MetalReflexWarpParams cwp19;
                if (!metal_reflex_compute_continuous_warp(
                        nctx, base_t, base_t + 0.01, W, H, fov_y,
                        (float)W / (float)H, &cwp19)) {
                    fprintf(stderr, "FAIL: Test 19 continuous warp\n");
                    metal_reflex_destroy(nctx);
                    return 22;
                }
                const double exp_cont =
                    conf19 * (double)max_warp19 *
                    tanh(((double)nst19.learned_gain_yaw * shaped * 0.01) /
                         (double)max_warp19);
                const double cont_err = fabs((double)cwp19.delta_yaw_rad - exp_cont);
                if (cont_err > max_cont_err19) max_cont_err19 = cont_err;

                MetalReflexExtrapWarpInput ei19;
                memset(&ei19, 0, sizeof(ei19));
                ei19.width = W; ei19.height = H;
                ei19.fov_y_rad = fov_y; ei19.aspect = (float)W / (float)H;
                ei19.alpha = 0.5f;
                ei19.extrap_obs_yaw_rad = 0.0f;
                ei19.extrap_obs_pitch_rad = 0.0f;
                ei19.use_context_input = true;
                ei19.frame_render_time_s = base_t;
                ei19.present_time_s = base_t + 0.01;
                MetalReflexWarpParams ewp19;
                if (!metal_reflex_compute_extrap_residual_warp(
                        nctx, &ei19, &ewp19)) {
                    fprintf(stderr, "FAIL: Test 19 extrap residual warp\n");
                    metal_reflex_destroy(nctx);
                    return 22;
                }
                const double exp_extrap =
                    (double)max_res19 * tanh(live_yaw / (double)max_res19);
                const double extrap_err = fabs((double)ewp19.delta_yaw_rad - exp_extrap);
                if (extrap_err > max_extrap_err19) max_extrap_err19 = extrap_err;
            }

            printf("  [v1.3 Online Nonlinear Stick Curve 24 frames] learned gamma=%.4f (true %.2f) dz=%.4f (true %.2f) gain=%.4f (true %.2f) | vel_err@[0.35,0.65,0.95]=[%.2f%%, %.2f%%, %.2f%%] linear_err@0.35=%.2f%% (%.2fx better) | curve warp max_err=%.2e/%.2e rad\n",
                   (double)nst19.learned_stick_gamma, (double)true_gamma19,
                   (double)nst19.learned_stick_deadzone, (double)true_dz19,
                   (double)nst19.learned_gain_yaw, (double)true_gain19,
                   nonlin_err19[0] * 100.0, nonlin_err19[1] * 100.0,
                   nonlin_err19[2] * 100.0, lin_err19[0] * 100.0,
                   nonlin_err19[0] > 1e-9 ? lin_err19[0] / nonlin_err19[0] : 999.0,
                   max_cont_err19, max_extrap_err19);
            if (!velocity_ok19 ||
                !(nst19.learned_stick_gamma >= 1.8f && nst19.learned_stick_gamma <= 2.2f) ||
                !(nst19.learned_stick_deadzone >= 0.08f && nst19.learned_stick_deadzone <= 0.12f) ||
                !(fabs((double)nst19.learned_gain_yaw - (double)true_gain19) < 0.10) ||
                !(nonlin_err19[0] * 3.0 < lin_err19[0]) ||
                !(max_cont_err19 < 1e-4) || !(max_extrap_err19 < 1e-4)) {
                fprintf(stderr, "FAIL: Test 19 nonlinear stick calibration failed (gamma=%.4f dz=%.4f gain=%.4f err035=%.2f%% lin035=%.2f%% cont=%.2e extrap=%.2e)\n",
                        (double)nst19.learned_stick_gamma,
                        (double)nst19.learned_stick_deadzone,
                        (double)nst19.learned_gain_yaw,
                        nonlin_err19[0] * 100.0, lin_err19[0] * 100.0,
                        max_cont_err19, max_extrap_err19);
                metal_reflex_destroy(nctx);
                return 22;
            }
            metal_reflex_destroy(nctx);
        }

        // --- Test 20 (v1.4): Action-Warp (Steering Lean + Aim/Trigger Recoil Kick + MV+Depth Character Lock) ---
        {
            MetalReflexConfig acfg_flags = {
                .max_frames_in_flight = 1,
                .safety_margin_ms = 0.75,
                .ema_alpha = 0.25,
                .enable_frame_warp = false,
                .target_fps = 0.0,
            };
            MetalReflexContext *actx =
                metal_reflex_create((__bridge void *)device, &acfg_flags);
            if (!actx) {
                fprintf(stderr, "FAIL: Test 20 action context create\n");
                return 23;
            }

            // 1) Disabled action config: apply_action_warp is a bit-exact no-op.
            MetalReflexActionConfig off20;
            memset(&off20, 0, sizeof(off20));
            metal_reflex_set_action_config(actx, &off20);
            MetalReflexWarpParams noop_base;
            memset(&noop_base, 0, sizeof(noop_base));
            noop_base.width = W;
            noop_base.height = H;
            noop_base.delta_yaw_rad = 0.03f;
            noop_base.delta_pitch_rad = -0.01f;
            noop_base.fov_y_rad = 65.0f * (float)M_PI / 180.0f;
            noop_base.aspect = (float)W / (float)H;
            noop_base.overscan_zoom = 1.02f;
            noop_base.reticle_pulse = 0.4f;
            noop_base.reticle_radius_px = 9.0f;
            MetalReflexWarpParams noop_after = noop_base;
            metal_reflex_record_action(actx, 1.0f, 0.0f, 1.0f, 0.9f, 0u, 0.0);
            metal_reflex_apply_action_warp(actx, 0.0, &noop_after);
            if (memcmp(&noop_base, &noop_after, sizeof(noop_base)) != 0) {
                fprintf(stderr, "FAIL: Test 20 disabled action warp was not a bit-exact no-op\n");
                metal_reflex_destroy(actx);
                return 23;
            }

            // 2) Enable steering lean + trigger kick; verify bounds, kick and exponential decay.
            MetalReflexActionConfig on20;
            memset(&on20, 0, sizeof(on20));
            on20.enable_steering_lean = true;
            on20.enable_trigger_kick = true;
            on20.enable_reticle_overlay = false;
            metal_reflex_set_action_config(actx, &on20);
            const float max_yaw20 = 0.35f * (float)M_PI / 180.0f;
            const float max_roll20 = 0.25f * (float)M_PI / 180.0f;
            MetalReflexWarpParams aw20;
            memset(&aw20, 0, sizeof(aw20));
            aw20.width = W;
            aw20.height = H;
            aw20.fov_y_rad = 65.0f * (float)M_PI / 180.0f;
            aw20.aspect = (float)W / (float)H;
            aw20.overscan_zoom = 1.0f;
            metal_reflex_record_action(actx, 1.0f, 0.0f, 0.0f, 0.0f, 0u, 0.0);
            metal_reflex_apply_action_warp(actx, 0.0, &aw20);
            const float steer_yaw0 = fabsf(aw20.delta_yaw_rad) * 180.0f / (float)M_PI;
            const float steer_roll0 = fabsf(aw20.delta_roll_rad) * 180.0f / (float)M_PI;
            if (!(fabsf(aw20.delta_yaw_rad) > 1e-4f) ||
                !(fabsf(aw20.delta_roll_rad) > 1e-4f) ||
                fabsf(aw20.delta_yaw_rad) > max_yaw20 + 1e-6f ||
                fabsf(aw20.delta_roll_rad) > max_roll20 + 1e-6f) {
                fprintf(stderr, "FAIL: Test 20 steering anticipation out of bounds (yaw=%.4f deg roll=%.4f deg)\n",
                        steer_yaw0, steer_roll0);
                metal_reflex_destroy(actx);
                return 23;
            }
            bool steer_decay_monotonic = true;
            float prev_steer_yaw = fabsf(aw20.delta_yaw_rad);
            for (int i = 1; i <= 20; ++i) {
                const double t = 0.008 * (double)i;
                metal_reflex_record_action(actx, 1.0f, 0.0f, 0.0f, 0.0f, 0u, t);
                MetalReflexWarpParams step_p;
                memset(&step_p, 0, sizeof(step_p));
                step_p.width = W; step_p.height = H;
                step_p.fov_y_rad = 65.0f * (float)M_PI / 180.0f;
                step_p.aspect = (float)W / (float)H;
                step_p.overscan_zoom = 1.0f;
                metal_reflex_apply_action_warp(actx, t, &step_p);
                const float cur_yaw_abs = fabsf(step_p.delta_yaw_rad);
                if (cur_yaw_abs > prev_steer_yaw + 1e-7f) steer_decay_monotonic = false;
                prev_steer_yaw = cur_yaw_abs;
                aw20 = step_p;
            }
            const float steer_yaw_final = fabsf(aw20.delta_yaw_rad) * 180.0f / (float)M_PI;
            const float steer_roll_final = fabsf(aw20.delta_roll_rad) * 180.0f / (float)M_PI;

            // Aim + trigger rising edge (LT=1 gate, RT 0 -> 0.9).
            const double t_kick = 0.200;
            metal_reflex_record_action(actx, 1.0f, 0.0f, 1.0f, 0.9f, 0u, t_kick);
            MetalReflexWarpParams kick_p;
            memset(&kick_p, 0, sizeof(kick_p));
            kick_p.width = W; kick_p.height = H;
            kick_p.fov_y_rad = 65.0f * (float)M_PI / 180.0f;
            kick_p.aspect = (float)W / (float)H;
            kick_p.overscan_zoom = 1.0f;
            metal_reflex_apply_action_warp(actx, t_kick, &kick_p);
            const float kick_pitch_deg = kick_p.delta_pitch_rad * 180.0f / (float)M_PI;
            const float kick_fov_punch = kick_p.overscan_zoom - 1.0f;
            MetalReflexStats kst20;
            metal_reflex_get_stats(actx, &kst20);
            if (!(fabsf(kick_pitch_deg - 0.18f) < 1e-3f) ||
                !(fabsf(kick_fov_punch - 0.004f) < 1e-4f) ||
                kst20.action_kicks_triggered != 1u) {
                fprintf(stderr, "FAIL: Test 20 trigger kick mismatch (pitch=%.4f deg fov=%.5f kicks=%llu)\n",
                        kick_pitch_deg, kick_fov_punch,
                        (unsigned long long)kst20.action_kicks_triggered);
                metal_reflex_destroy(actx);
                return 23;
            }
            MetalReflexWarpParams kick_last = kick_p;
            for (int i = 1; i <= 20; ++i) {
                const double t = t_kick + 0.008 * (double)i;
                metal_reflex_record_action(actx, 1.0f, 0.0f, 1.0f, 0.9f, 0u, t);
                MetalReflexWarpParams step_p;
                memset(&step_p, 0, sizeof(step_p));
                step_p.width = W; step_p.height = H;
                step_p.fov_y_rad = 65.0f * (float)M_PI / 180.0f;
                step_p.aspect = (float)W / (float)H;
                step_p.overscan_zoom = 1.0f;
                metal_reflex_apply_action_warp(actx, t, &step_p);
                kick_last = step_p;
            }
            const float kick_pitch_final = fabsf(kick_last.delta_pitch_rad) * 180.0f / (float)M_PI;
            metal_reflex_get_stats(actx, &kst20);
            if (!(steer_yaw_final < 0.01f) || !(steer_roll_final < 0.01f) ||
                !(kick_pitch_final < 0.01f) || kst20.action_kicks_triggered != 1u) {
                fprintf(stderr, "FAIL: Test 20 action decay failed (steer=%.4f/%.4f deg kick=%.4f deg kicks=%llu)\n",
                        steer_yaw_final, steer_roll_final, kick_pitch_final,
                        (unsigned long long)kst20.action_kicks_triggered);
                metal_reflex_destroy(actx);
                return 23;
            }

            // 3) GPU MV+Depth character lock with active roll + pitch kick + FOV punch.
            const float near20 = 0.1f, far20 = 100.0f;
            const float fov20 = 65.0f * (float)M_PI / 180.0f;
            const float aspect20 = (float)W / (float)H;
            const float yaw20 = 1.5f * (float)M_PI / 180.0f;
            const float fg_cut20 = 4.0f;
            const float plane_b20 = 0.05f;
            const float tan_y20 = tanf(fov20 * 0.5f);
            const float plane_a20 = 1.8f * (tan_y20 - plane_b20);
            const float char_z20 = 2.4f;
            const uint32_t cx0_20 = (uint32_t)((double)W * 0.42);
            const uint32_t cx1_20 = (uint32_t)((double)W * 0.58);
            const uint32_t cy0_20 = (uint32_t)((double)H * 0.37);
            const uint32_t cy1_20 = (uint32_t)((double)H * 0.79);

            float *mv20_cpu = malloc((size_t)W * H * 2 * sizeof(float));
            float *md20_cpu = malloc((size_t)W * H * sizeof(float));
            if (!mv20_cpu || !md20_cpu) {
                fprintf(stderr, "FAIL: Test 20 allocation\n");
                metal_reflex_destroy(actx);
                return 23;
            }
            MTLTextureDescriptor *mv20_desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float
                                                                   width:W height:H mipmapped:NO];
            mv20_desc.usage = MTLTextureUsageShaderRead;
            mv20_desc.storageMode = MTLStorageModeShared;
            id<MTLTexture> tex_mv20 = [device newTextureWithDescriptor:mv20_desc];
            if (!tex_mv20) {
                fprintf(stderr, "FAIL: Test 20 MV texture allocation\n");
                free(mv20_cpu);
                free(md20_cpu);
                metal_reflex_destroy(actx);
                return 23;
            }
            render_road_scene(old_cpu, md20_cpu, mv20_cpu, W, H,
                              0.0f, 0.0f, fov20, near20, far20,
                              plane_a20, plane_b20, char_z20,
                              cx0_20, cx1_20, cy0_20, cy1_20, yaw20);
            [tex_in replaceRegion:region mipmapLevel:0 withBytes:old_cpu bytesPerRow:W * 4];
            [tex_depth replaceRegion:region mipmapLevel:0 withBytes:md20_cpu bytesPerRow:W * 4];
            [tex_mv20 replaceRegion:region mipmapLevel:0 withBytes:mv20_cpu bytesPerRow:W * 8];

            MetalReflexWarpParams wp20;
            memset(&wp20, 0, sizeof(wp20));
            wp20.width = W;
            wp20.height = H;
            wp20.delta_yaw_rad = yaw20;
            wp20.delta_pitch_rad = 0.0f;
            wp20.fov_y_rad = fov20;
            wp20.aspect = aspect20;
            wp20.depth_reversed_z = true;
            wp20.near_plane = near20;
            wp20.far_plane = far20;
            wp20.foreground_lock_depth_m = fg_cut20;
            wp20.auto_foreground_lock = false;
            wp20.mv_scale_x = 1.0f / (float)W;
            wp20.mv_scale_y = 1.0f / (float)H;
            wp20.fg_static_mv_max_px = 0.0f;
            wp20.overscan_zoom = 1.12f; // headroom for roll+pitch+yaw; auto_overscan off => known zoom
            wp20.auto_overscan = false;
            wp20.max_overscan_zoom = 1.25f;

            // Reset action state and apply an active steering+aim trigger frame at t=0.
            metal_reflex_set_action_config(actx, &on20);
            metal_reflex_record_action(actx, 1.0f, 0.0f, 1.0f, 0.9f, 0u, 0.0);
            metal_reflex_apply_action_warp(actx, 0.0, &wp20);
            if (!(fabsf(wp20.delta_roll_rad) > 1e-4f) ||
                !(wp20.delta_pitch_rad > 1e-4f) ||
                !(wp20.overscan_zoom > 1.12f)) {
                fprintf(stderr, "FAIL: Test 20 GPU warp params missing active action warp\n");
                tex_mv20 = nil;
                free(mv20_cpu); free(md20_cpu);
                metal_reflex_destroy(actx);
                return 23;
            }
            const float eff_zoom20 = wp20.overscan_zoom;
            const float inv_z20 = 1.0f / eff_zoom20;

            double act_times[5] = { 0.0 };
            for (int iter = 0; iter < 7; ++iter) {
                id<MTLCommandBuffer> cb20 = [queue commandBuffer];
                if (!metal_reflex_encode_frame_warp_mv(ctx, (__bridge void *)cb20,
                        (__bridge void *)tex_in, (__bridge void *)tex_depth,
                        (__bridge void *)tex_mv20, NULL,
                        (__bridge void *)tex_out, &wp20)) {
                    fprintf(stderr, "FAIL: Test 20 MV+Depth action warp encode\n");
                    tex_mv20 = nil;
                    free(mv20_cpu); free(md20_cpu);
                    metal_reflex_destroy(actx);
                    return 23;
                }
                [cb20 commit];
                [cb20 waitUntilCompleted];
                if (iter >= 2) {
                    act_times[iter - 2] =
                        (cb20.GPUEndTime - cb20.GPUStartTime) * 1000.0;
                }
            }
            const double act_gpu_median = median_double(act_times, 5);
            [tex_out getBytes:out_cpu bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];

            size_t act_char_mismatches = 0, act_char_pixels = 0, act_leaks = 0;
            const float exp_x0 = 0.5f * (float)W + ((float)cx0_20 - 0.5f * (float)W) * eff_zoom20;
            const float exp_x1 = 0.5f * (float)W + ((float)cx1_20 - 0.5f * (float)W) * eff_zoom20;
            const float exp_y0 = 0.5f * (float)H + ((float)cy0_20 - 0.5f * (float)H) * eff_zoom20;
            const float exp_y1 = 0.5f * (float)H + ((float)cy1_20 - 0.5f * (float)H) * eff_zoom20;
            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    const size_t idx = (size_t)y * W + x;
                    const bool in_orig_char =
                        (x >= cx0_20 && x < cx1_20 && y >= cy0_20 && y < cy1_20);
                    if (in_orig_char) {
                        const bool interior =
                            (x >= cx0_20 + 3 && x + 3 < cx1_20 &&
                             y >= cy0_20 + 3 && y + 3 < cy1_20);
                        if (!interior) continue;
                        act_char_pixels++;
                        const float ux = ((float)x + 0.5f) / (float)W;
                        const float uy = ((float)y + 0.5f) / (float)H;
                        const float zx = ((ux - 0.5f) * inv_z20 + 0.5f) * (float)W - 0.5f;
                        const float zy = ((uy - 0.5f) * inv_z20 + 0.5f) * (float)H - 0.5f;
                        const int x0 = (int)floorf(zx), y0 = (int)floorf(zy);
                        const float fx = zx - (float)x0, fy = zy - (float)y0;
                        const int xi0 = x0 < 0 ? 0 : (x0 >= (int)W ? (int)W - 1 : x0);
                        const int yi0 = y0 < 0 ? 0 : (y0 >= (int)H ? (int)H - 1 : y0);
                        const int xi1 = (xi0 + 1 >= (int)W) ? (int)W - 1 : xi0 + 1;
                        const int yi1 = (yi0 + 1 >= (int)H) ? (int)H - 1 : yi0 + 1;
                        const size_t i00 = (size_t)yi0 * W + (size_t)xi0;
                        const size_t i10 = (size_t)yi0 * W + (size_t)xi1;
                        const size_t i01 = (size_t)yi1 * W + (size_t)xi0;
                        const size_t i11 = (size_t)yi1 * W + (size_t)xi1;
                        for (int c = 0; c < 3; ++c) {
                            const float exp_c =
                                (1.0f - fx) * (1.0f - fy) * (float)old_cpu[i00 * 4 + c] +
                                fx * (1.0f - fy) * (float)old_cpu[i10 * 4 + c] +
                                (1.0f - fx) * fy * (float)old_cpu[i01 * 4 + c] +
                                fx * fy * (float)old_cpu[i11 * 4 + c];
                            if (fabsf((float)out_cpu[idx * 4 + c] - exp_c) > 3.0f) {
                                act_char_mismatches++;
                                break;
                            }
                        }
                    } else {
                        // Character colour must never leak beyond its zoom-expanded footprint.
                        const bool near_char =
                            ((float)x >= exp_x0 - 8.0f && (float)x <= exp_x1 + 8.0f &&
                             (float)y >= exp_y0 - 8.0f && (float)y <= exp_y1 + 8.0f);
                        if (!near_char &&
                            out_cpu[idx * 4 + 0] > 195 &&
                            out_cpu[idx * 4 + 1] < 60 &&
                            out_cpu[idx * 4 + 2] < 60) {
                            act_leaks++;
                        }
                    }
                }
            }
            printf("  [v1.4 Action-Warp: Steering Lean + Trigger Kick + MV+Depth Lock @ 1080p] steer0=%.4f/%.4f deg -> 160ms %.4f/%.4f deg | kick=%.4f deg fov=+%.3f%% -> 160ms %.4f deg | GPU=%.3f ms | char_mis=%zu/%zu | leaks=%zu\n",
                   steer_yaw0, steer_roll0, steer_yaw_final, steer_roll_final,
                   kick_pitch_deg, kick_fov_punch * 100.0f, kick_pitch_final,
                   act_gpu_median, act_char_mismatches, act_char_pixels, act_leaks);
            if (act_char_mismatches != 0 || act_char_pixels != 134848 ||
                act_leaks != 0 || !(act_gpu_median < 0.18) ||
                !steer_decay_monotonic) {
                fprintf(stderr, "FAIL: Test 20 action-warp GPU check failed (mis=%zu/%zu leaks=%zu gpu=%.3f ms mono=%d)\n",
                        act_char_mismatches, act_char_pixels, act_leaks,
                        act_gpu_median, steer_decay_monotonic ? 1 : 0);
                tex_mv20 = nil;
                free(mv20_cpu); free(md20_cpu);
                metal_reflex_destroy(actx);
                return 23;
            }
            tex_mv20 = nil;
            free(mv20_cpu);
            free(md20_cpu);
            metal_reflex_destroy(actx);
        }

        // --- Test 21 (v1.4): Reactive 144-300 Hz Reticle Overlay + Late-Latching Input-Read Offset ---
        {
            const float fov21 = 65.0f * (float)M_PI / 180.0f;
            const float aspect21 = (float)W / (float)H;
            render_panorama(old_cpu, W, H, 0.0f, 0.0f, fov21);
            [tex_in replaceRegion:region mipmapLevel:0 withBytes:old_cpu bytesPerRow:W * 4];

            MetalReflexWarpParams wp21;
            memset(&wp21, 0, sizeof(wp21));
            wp21.width = W;
            wp21.height = H;
            wp21.delta_yaw_rad = 0.5f * (float)M_PI / 180.0f;
            wp21.delta_pitch_rad = -0.25f * (float)M_PI / 180.0f;
            wp21.fov_y_rad = fov21;
            wp21.aspect = aspect21;

            uint8_t *base21 = malloc((size_t)W * H * 4);
            uint8_t *pulse0_21 = malloc((size_t)W * H * 4);
            uint8_t *pulse1_21 = malloc((size_t)W * H * 4);
            if (!base21 || !pulse0_21 || !pulse1_21) {
                fprintf(stderr, "FAIL: Test 21 allocation\n");
                return 24;
            }

            // 1) Reticle disabled is bit-exact old behaviour (zero reticle fields vs enabled=false).
            MetalReflexWarpParams wp21_off = wp21;
            wp21_off.enable_reticle_overlay = false;
            wp21_off.reticle_pulse = 0.0f;
            wp21_off.reticle_radius_px = 0.0f;
            {
                id<MTLCommandBuffer> cb21 = [queue commandBuffer];
                if (!metal_reflex_encode_frame_warp(ctx, (__bridge void *)cb21,
                        (__bridge void *)tex_in, (__bridge void *)tex_out, &wp21_off)) {
                    fprintf(stderr, "FAIL: Test 21 baseline encode\n");
                    return 24;
                }
                [cb21 commit];
                [cb21 waitUntilCompleted];
                [tex_out getBytes:base21 bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
            }
            MetalReflexWarpParams wp21_off2 = wp21_off;
            wp21_off2.reticle_pulse = 0.85f;
            wp21_off2.reticle_radius_px = 3.0f;
            {
                id<MTLCommandBuffer> cb21 = [queue commandBuffer];
                if (!metal_reflex_encode_frame_warp(ctx, (__bridge void *)cb21,
                        (__bridge void *)tex_in, (__bridge void *)tex_out, &wp21_off2)) {
                    fprintf(stderr, "FAIL: Test 21 off encode\n");
                    return 24;
                }
                [cb21 commit];
                [cb21 waitUntilCompleted];
                [tex_out getBytes:pulse0_21 bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
            }
            if (memcmp(base21, pulse0_21, (size_t)W * H * 4) != 0) {
                fprintf(stderr, "FAIL: Test 21 reticle-disabled output not bit-exact\n");
                return 24;
            }

            // 2) Reticle pulse=0.0 vs pulse=1.0: crisp changes strictly inside +/-20 px center box.
            MetalReflexWarpParams wp21_p0 = wp21;
            wp21_p0.enable_reticle_overlay = true;
            wp21_p0.reticle_pulse = 0.0f;
            wp21_p0.reticle_radius_px = 6.0f;
            {
                id<MTLCommandBuffer> cb21 = [queue commandBuffer];
                if (!metal_reflex_encode_frame_warp(ctx, (__bridge void *)cb21,
                        (__bridge void *)tex_in, (__bridge void *)tex_out, &wp21_p0)) {
                    fprintf(stderr, "FAIL: Test 21 pulse0 encode\n");
                    return 24;
                }
                [cb21 commit];
                [cb21 waitUntilCompleted];
                [tex_out getBytes:pulse0_21 bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
            }
            MetalReflexWarpParams wp21_p1 = wp21_p0;
            wp21_p1.reticle_pulse = 1.0f;
            {
                id<MTLCommandBuffer> cb21 = [queue commandBuffer];
                if (!metal_reflex_encode_frame_warp(ctx, (__bridge void *)cb21,
                        (__bridge void *)tex_in, (__bridge void *)tex_out, &wp21_p1)) {
                    fprintf(stderr, "FAIL: Test 21 pulse1 encode\n");
                    return 24;
                }
                [cb21 commit];
                [cb21 waitUntilCompleted];
                [tex_out getBytes:pulse1_21 bytesPerRow:W * 4 fromRegion:region mipmapLevel:0];
            }
            const float cx21 = 0.5f * (float)W;
            const float cy21 = 0.5f * (float)H;
            size_t base_vs_p0_inside = 0, base_vs_p0_outside = 0;
            size_t p0_vs_p1_inside = 0, p0_vs_p1_outside = 0;
            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    const size_t idx = ((size_t)y * W + x) * 4;
                    const float dx = ((float)x + 0.5f) - cx21;
                    const float dy = ((float)y + 0.5f) - cy21;
                    const bool in_box = (fabsf(dx) <= 20.0f && fabsf(dy) <= 20.0f);
                    bool diff_b0 = false, diff_01 = false;
                    for (int c = 0; c < 3; ++c) {
                        if (abs((int)pulse0_21[idx + c] - (int)base21[idx + c]) > 6) diff_b0 = true;
                        if (abs((int)pulse1_21[idx + c] - (int)pulse0_21[idx + c]) > 6) diff_01 = true;
                    }
                    if (in_box) {
                        if (diff_b0) base_vs_p0_inside++;
                        if (diff_01) p0_vs_p1_inside++;
                    } else {
                        if (memcmp(pulse0_21 + idx, base21 + idx, 4) != 0) base_vs_p0_outside++;
                        if (memcmp(pulse1_21 + idx, pulse0_21 + idx, 4) != 0) p0_vs_p1_outside++;
                    }
                }
            }
            if (base_vs_p0_inside < 20 || p0_vs_p1_inside < 20 ||
                base_vs_p0_outside != 0 || p0_vs_p1_outside != 0) {
                fprintf(stderr, "FAIL: Test 21 reticle geometry/pulse failed (vis=%zu pulse_diffs=%zu outside=%zu/%zu)\n",
                        base_vs_p0_inside, p0_vs_p1_inside,
                        base_vs_p0_outside, p0_vs_p1_outside);
                return 24;
            }

            // 3) x10 coupled extrapolation warp with reticle enabled: GPU median < 0.045 ms.
            const float theta_yaw21 = 0.6f * (float)M_PI / 180.0f;
            const float theta_pitch21 = 0.25f * (float)M_PI / 180.0f;
            // Use a uniform depth plane for the pure-rotation fast path.
            float *d21_cpu = malloc((size_t)W * H * sizeof(float));
            if (!d21_cpu) {
                fprintf(stderr, "FAIL: Test 21 depth allocation\n");
                return 24;
            }
            const float d21_val = ndc_depth_from_z(6.0f, 0.1f, 100.0f, true);
            for (size_t i = 0; i < (size_t)W * H; ++i) d21_cpu[i] = d21_val;
            [tex_depth replaceRegion:region mipmapLevel:0 withBytes:d21_cpu bytesPerRow:W * 4];
            free(d21_cpu);

            MetalReflexExtrapWarpInput ei21;
            memset(&ei21, 0, sizeof(ei21));
            ei21.width = W; ei21.height = H;
            ei21.fov_y_rad = fov21;
            ei21.aspect = aspect21;
            ei21.alpha = 0.5f;
            ei21.delta_yaw_rad = 0.5f * theta_yaw21;
            ei21.delta_pitch_rad = 0.5f * theta_pitch21;
            ei21.extrap_obs_yaw_rad = theta_yaw21;
            ei21.extrap_obs_pitch_rad = theta_pitch21;
            ei21.near_plane = 0.1f;
            ei21.far_plane = 100.0f;
            ei21.depth_reversed_z = true;
            ei21.has_depth = true;
            ei21.max_overscan_zoom = 1.12f;
            MetalReflexWarpParams expwp21;
            if (!metal_reflex_compute_extrap_residual_warp(ctx, &ei21, &expwp21)) {
                fprintf(stderr, "FAIL: Test 21 coupled warp compute\n");
                return 24;
            }
            expwp21.enable_reticle_overlay = true;
            expwp21.reticle_pulse = 0.5f;
            expwp21.reticle_radius_px = 6.0f;
            double x10_times[11] = { 0.0 };
            for (int iter = 0; iter < 13; ++iter) {
                id<MTLCommandBuffer> cb21 = [queue commandBuffer];
                if (!metal_reflex_encode_frame_warp_ex(ctx, (__bridge void *)cb21,
                        (__bridge void *)tex_in, (__bridge void *)tex_depth, NULL,
                        (__bridge void *)tex_out, &expwp21)) {
                    fprintf(stderr, "FAIL: Test 21 coupled x10 encode\n");
                    return 24;
                }
                [cb21 commit];
                [cb21 waitUntilCompleted];
                if (iter >= 2) {
                    x10_times[iter - 2] =
                        (cb21.GPUEndTime - cb21.GPUStartTime) * 1000.0;
                }
            }
            const double x10_reticle_gpu_ms = median_double(x10_times, 11);
            if (!(x10_reticle_gpu_ms < 0.045)) {
                fprintf(stderr, "FAIL: Test 21 reticle x10 coupled warp too slow (%.4f ms)\n",
                        x10_reticle_gpu_ms);
                return 24;
            }

            // 4) Reflex 1 late-latching input-read alignment telemetry.
            metal_reflex_mark_sim_start(ctx);
            spin_ms(0.25);
            metal_reflex_mark_input_read(ctx);
            MetalReflexStats st21;
            memset(&st21, 0, sizeof(st21));
            metal_reflex_get_stats(ctx, &st21);
            if (!(st21.ema_input_read_offset_ms > 0.0) ||
                !(st21.ema_input_read_offset_ms < 50.0)) {
                fprintf(stderr, "FAIL: Test 21 mark_input_read offset invalid (%.4f ms)\n",
                        st21.ema_input_read_offset_ms);
                return 24;
            }
            printf("  [v1.4 Reticle Overlay + Input-Read Alignment] off_bit_exact=1 | pulse0_pixels=%zu pulse_diffs=%zu outside_diffs=%zu/%zu | x10_reticle_gpu_median=%.4f ms | input_read_offset=%.3f ms\n",
                   base_vs_p0_inside, p0_vs_p1_inside,
                   base_vs_p0_outside, p0_vs_p1_outside,
                   x10_reticle_gpu_ms, st21.ema_input_read_offset_ms);
            free(base21);
            free(pulse0_21);
            free(pulse1_21);
        }

        metal_reflex_destroy(ctx);
        free(old_cpu);
        free(gt_cpu);
        free(out_cpu);
        free(old_plane);
        free(gt_plane);
        free(ui_cpu);
        free(depth_cpu);
        printf("ALL metal-reflex GPU TESTS PASSED! (21/21)\n");
        return 0;
    }
}
