# Integration Guide — `libmetal_reflex.dylib` (v1.0.0)

This guide shows copy-pasteable integration for native Metal renderers and Wine/Metal bridges. The library exposes a pure C ABI in [`include/metal_reflex.h`](../include/metal_reflex.h), ships as a universal binary (`x86_64` + `arm64`), and embeds the MSL 3.2 kernels (frame warp + MV camera estimator) so no external `.metal` file is needed at runtime.

## 1. Build artifact

```sh
make clean && make test
make bench
lipo -info build/libmetal_reflex.dylib
# Architectures in the fat file: build/libmetal_reflex.dylib are: x86_64 arm64
```

The artifact is `build/libmetal_reflex.dylib`. It depends only on `Foundation` and `Metal`. The embedded shader is generated into `build/reflex_shader_embed.h` and compiled into the dylib.

## 2. Frame-loop contract

```text
Real frame N (e.g. 30 FPS):
  1. metal_reflex_sleep(ctx)                  // right BEFORE sampling input; 1-in-flight + optional target_fps
  2. metal_reflex_mark_sim_start(ctx)
  3. sample input, run simulation
  4. render scene -> color_in, depth_in (R32Float), mv_tex (RG32Float), hud_tex
  5. metal_reflex_observe_mv_async(ctx, cb, mv_tex, depth_in, ...)   // non-blocking MV observation + FG suggestion
  6. metal_reflex_compute_continuous_warp(...) or compute_lead_warp(...) -> wp
     wp.auto_foreground_lock = true;       // v0.9: automatic character anchor, no manual cutoff
     wp.mv_scale_x = 1/W; wp.mv_scale_y = 1/H;  // v1.0: MV+Depth character-only lock
     wp.fg_static_mv_max_px = 0.0f;        // <= 0 => auto-derived from camera rotation
  7. metal_reflex_encode_frame_warp_mv(ctx, cb, color_in, depth_in, mv_tex,
                                       hud_tex, color_out, &wp)
     // Legacy depth-only path: metal_reflex_encode_frame_warp_ex(...) forwards with mv_in = NULL
  8. metal_reflex_mark_sim_end(ctx)
  9. metal_reflex_attach_command_buffer(ctx, cb)
 10. commit + present

Extrapolated subframes k = 1..9 (x10 -> 300 FPS, alpha = k / 10):
  libmetal-mfg generates sub_color / sub_depth from real frame N
  metal_reflex_compute_extrap_residual_warp(ctx, &xi, &xwp)
      xi.use_context_input = true
      xi.frame_render_time_s = real_render_t, xi.present_time_s = sub_present_t
  xwp.auto_foreground_lock = true;
  // Optional v1.0: set xwp.mv_scale_x/y + fg_static_mv_max_px and call
  // metal_reflex_encode_frame_warp_mv(ctx, sub_cb, sub_color, sub_depth, mv_tex,
  //                                   hud_tex, present_color, &xwp)
  metal_reflex_encode_frame_warp_ex(ctx, sub_cb, sub_color, sub_depth, hud_tex,
                                    present_color, &xwp)
  commit + present

Next frame / after completion:
  poll metal_reflex_poll_observed_camera(ctx, &obs_yaw, &obs_pitch)
  feed metal_reflex_feed_camera_observation(ctx, last_input_x, last_input_y,
                                            obs_yaw, obs_pitch, frame_dt_s)
```

Late-latch note: for the tightest result, sample input and the late camera pose as late as possible, encode the scene, then encode the warp into the same command buffer after the scene render and before `present`. Use distinct source and destination textures (ping-pong or drawable texture) to avoid read/write hazards.

### Textures and parameters

- `color_in` / `color_out`: `id<MTLTexture>` (`RGBA8Unorm` / `BGRA8Unorm`), `width × height`.
- `depth_in`: optional `id<MTLTexture>` in `MTLPixelFormatR32Float`, layout matching `params->depth_reversed_z`, `near_plane`, `far_plane`. Pass `NULL` for pure rotational warp.
- `mv_tex` / `mv_in` (v1.0): optional `RG32Float` (or `RG16Float`), `xy = previous_uv - current_uv`, scaled to UV by `mv_scale_x/y` (1/W, 1/H for pixel-space vectors). Pass `NULL` to `metal_reflex_encode_frame_warp_mv()` to get legacy depth-only behaviour.
- `ui_tex` / `ui_in`: optional HUD texture sampled 1:1 at output pixel coordinates after the warp. Opaque pixels (`alpha = 1`) are written bit-exactly.
- `MetalReflexWarpParams.delta_yaw_rad` / `delta_pitch_rad`: camera rotation since the rendered frame was sampled, using `p_old = R_y(yaw) * R_x(pitch) * p_new + delta_pos`.
- `delta_pos[3]`: translation delta in old-camera space (`+x` right, `+y` down, `+z` forward).
- `foreground_lock_depth_m`: explicit view-space cutoff in meters. Pixels with `view_z <= cutoff` are screen-anchored; 1–2 px boundary pixels are softly feathered.
- `auto_foreground_lock` (v0.9, default `false` via zero-init): when `true`, `foreground_lock_depth_m <= 0`, and `depth_in != NULL`, the encoder decodes the latest GPU MV-estimator foreground suggestion with this frame's `near_plane`, `far_plane`, and `depth_reversed_z`. One boolean flag gives automatic third-person character anchoring with zero manual depth tuning. The suggestion is temporally smoothed in v1.0 (instant snap from zero, EMA `alpha = 0.18` while tracked, immediate reset on empty scenes).
- `mv_scale_x`, `mv_scale_y` (v1.0, zero-init disables): raw `mv_in` to normalized UV delta (same convention as `metal_reflex_observe_mv_async()`).
- `fg_static_mv_max_px` (v1.0): static screen-space speed ceiling in pixels/frame for the near-pixel lock; `<= 0.0f` auto-derives `clamp(0.30 * expected_bg_mv_px, 2.5f, 12.0f)` from requested/observed camera rotation. Near road/ground pixels moving faster than this stay unlocked and warp continuously with the background (zero depth-contour tearing).
- `overscan_zoom`, `auto_overscan`, `max_overscan_zoom`: optional uniform zoom (`>= 1.0`) so rotated rays stay inside the source frame. `metal_reflex_compute_lead_warp()` releases its overscan envelope smoothly to `1.0000×` after `0.25 s` at rest.

### Threading and lifecycle

- Create one `MetalReflexContext` per `MTLDevice`/renderer. Internal state is mutex-protected.
- Call `metal_reflex_sleep` on the render thread; encode warps in command-buffer submission order.
- Keep the context alive until all command buffers have completed, then call `metal_reflex_destroy`.
- `metal_reflex_attach_command_buffer` must be called before `[cb commit]`.

---

## 3. Complete C integration — Reflex 1 + Reflex 2 + coupled `x10` extrapolation

The host/bridge supplies opaque Metal pointers (`id<MTLDevice>`, `id<MTLCommandBuffer>`, `id<MTLTexture>` bridged as `void *`). The render call below shows the full v1.0 real-frame + extrapolated-subframe loop, including MV+Depth character-only foreground lock and calibrated live-input extrapolation.

```c
#include "metal_reflex.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define REFLEX_X10_SUBFRAMES 9

typedef struct FrameMetal {
    void *command_buf;         /* id<MTLCommandBuffer>          */
    void *real_color_in;       /* id<MTLTexture> (real scene)   */
    void *real_depth_in;       /* id<MTLTexture> R32Float       */
    void *mv_tex;              /* id<MTLTexture> RG32Float      */
    void *hud_tex;             /* id<MTLTexture> RGBA8/BGRA8    */
    void *real_color_out;      /* id<MTLTexture> present target */
    void *sub_color[REFLEX_X10_SUBFRAMES];        /* libmetal-mfg outputs */
    void *sub_depth[REFLEX_X10_SUBFRAMES];
    void *sub_command_buf[REFLEX_X10_SUBFRAMES];
} FrameMetal;

/* Called once per real frame with input already sampled by the host.
 * The host renderer encodes its scene into real_color_in / real_depth_in /
 * mv_tex / hud_tex, and libmetal-mfg generates the 9 extrapolated subframes
 * (including their own depth if available). */
bool reflex_render_frame_x10(
    MetalReflexContext *ctx,
    const FrameMetal *fm,
    uint32_t width, uint32_t height,
    float fov_y_rad,
    bool depth_reversed_z,
    float near_plane, float far_plane,
    float late_yaw_rad, float late_pitch_rad,
    float latest_obs_yaw_rad, float latest_obs_pitch_rad,
    const float late_pos[3],
    double real_render_time_s,
    double subframe_period_s)
{
    const float aspect = (float)width / (float)height;

    /* ---- Reflex 1: sleep right before input sampling (host may sample input
     *      immediately before calling this function when integrated inline). */
    metal_reflex_sleep(ctx);
    metal_reflex_mark_sim_start(ctx);

    /* ---- Real frame N: encode non-blocking MV observation into the same cb.
     *      This also publishes the automatic foreground-lock suggestion. */
    if (!metal_reflex_observe_mv_async(
            ctx, fm->command_buf, fm->mv_tex, fm->real_depth_in,
            width, height,
            1.0f / (float)width, 1.0f / (float)height,
            fov_y_rad, aspect, depth_reversed_z)) {
        return false;
    }

    /* ---- Real frame N: Reflex 2 late-latch warp with automatic FG lock. */
    MetalReflexWarpParams real_wp;
    memset(&real_wp, 0, sizeof(real_wp));
    real_wp.width = width;
    real_wp.height = height;
    real_wp.delta_yaw_rad = late_yaw_rad;
    real_wp.delta_pitch_rad = late_pitch_rad;
    real_wp.fov_y_rad = fov_y_rad;
    real_wp.aspect = aspect;
    real_wp.delta_pos[0] = late_pos[0];
    real_wp.delta_pos[1] = late_pos[1];
    real_wp.delta_pos[2] = late_pos[2];
    real_wp.depth_reversed_z = depth_reversed_z;
    real_wp.near_plane = near_plane;
    real_wp.far_plane = far_plane;
    real_wp.foreground_lock_depth_m = 0.0f;   /* automatic: no manual tuning */
    real_wp.auto_foreground_lock = true;      /* v0.9 zero-readback FG lock  */
    real_wp.mv_scale_x = 1.0f / (float)width; /* v1.0 MV+Depth character-only */
    real_wp.mv_scale_y = 1.0f / (float)height;/* lock (road stays unlocked)  */
    real_wp.fg_static_mv_max_px = 0.0f;       /* <= 0 => host auto-derive    */
    if (!metal_reflex_encode_frame_warp_mv(
            ctx, fm->command_buf,
            fm->real_color_in, fm->real_depth_in, fm->mv_tex, fm->hud_tex,
            fm->real_color_out, &real_wp)) {
        return false;
    }

    metal_reflex_mark_sim_end(ctx);
    metal_reflex_attach_command_buffer(ctx, fm->command_buf);

    /* ---- Coupled x10 zero-holdback extrapolation subframes (alpha = k/10).
     *      Steady motion produces residual == 0; stops/reversals correct in
     *      one 3.333 ms subframe. Live delta is integrated from the context's
     *      calibrated live-input and relative-pointer rings. */
    for (uint32_t k = 1; k <= REFLEX_X10_SUBFRAMES; ++k) {
        const float alpha = (float)k / 10.0f;
        const double present_t = real_render_time_s +
            (double)k * subframe_period_s;

        MetalReflexExtrapWarpInput xi;
        memset(&xi, 0, sizeof(xi));
        xi.width = width;
        xi.height = height;
        xi.fov_y_rad = fov_y_rad;
        xi.aspect = aspect;
        xi.alpha = alpha;
        xi.extrap_obs_yaw_rad = latest_obs_yaw_rad;
        xi.extrap_obs_pitch_rad = latest_obs_pitch_rad;
        xi.delta_pos[0] = late_pos[0];
        xi.delta_pos[1] = late_pos[1];
        xi.delta_pos[2] = late_pos[2];
        xi.extrap_obs_pos[0] = late_pos[0];
        xi.extrap_obs_pos[1] = late_pos[1];
        xi.extrap_obs_pos[2] = late_pos[2];
        xi.near_plane = near_plane;
        xi.far_plane = far_plane;
        xi.depth_reversed_z = depth_reversed_z;
        xi.has_depth = (fm->sub_depth[k - 1] != NULL);
        xi.foreground_lock_depth_m = 0.0f;
        xi.max_overscan_zoom = 1.12f;
        xi.use_context_input = true;
        xi.frame_render_time_s = real_render_time_s;
        xi.present_time_s = present_t;

        MetalReflexWarpParams sub_wp;
        if (!metal_reflex_compute_extrap_residual_warp(ctx, &xi, &sub_wp)) {
            return false;
        }
        sub_wp.auto_foreground_lock = true;
        /* Optional v1.0 MV+Depth lock on subframes too: set mv_scale_x/y,
         * fg_static_mv_max_px and call metal_reflex_encode_frame_warp_mv(). */

        if (!metal_reflex_encode_frame_warp_ex(
                ctx, fm->sub_command_buf[k - 1],
                fm->sub_color[k - 1], fm->sub_depth[k - 1], fm->hud_tex,
                /* present target for this subframe */ fm->real_color_out,
                &sub_wp)) {
            return false;
        }
    }
    return true;
}
```

### Polling, calibration, and live input

```c
/* High-frequency input thread (250-1000 Hz monotonic clock): */
metal_reflex_record_live_input(ctx, stick_x, stick_y, now_s);
metal_reflex_record_relative_delta(ctx, mouse_dx, mouse_dy, now_s);

/* Render thread, after the previous real frame's GPU work completes: */
float obs_yaw = 0.0f, obs_pitch = 0.0f;
if (metal_reflex_poll_observed_camera(ctx, &obs_yaw, &obs_pitch)) {
    metal_reflex_feed_camera_observation(ctx, last_input_x, last_input_y,
                                         obs_yaw, obs_pitch, frame_dt_s);
    metal_reflex_on_real_frame_observed(ctx, obs_yaw, obs_pitch, frame_dt_s);
}
```

`metal_reflex_feed_camera_observation()` ignores deadzone inputs, zero-rotation menus, camera-cut spikes, and innovation outliers. `camera_gain_confidence` gates continuous/extrapolation warps to exact zero until calibration converges.

### `dlopen` loader (no link-time dependency)

```c
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include "metal_reflex.h"

typedef struct ReflexApi {
    MetalReflexContext *(*create)(void *, const MetalReflexConfig *);
    void (*destroy)(MetalReflexContext *);
    void (*sleep_fn)(MetalReflexContext *);
    void (*mark_sim_start)(MetalReflexContext *);
    void (*mark_sim_end)(MetalReflexContext *);
    void (*attach_command_buffer)(MetalReflexContext *, void *);
    bool (*encode_frame_warp_ex)(MetalReflexContext *, void *, void *, void *,
                                 void *, void *, const MetalReflexWarpParams *);
    bool (*encode_frame_warp_mv)(MetalReflexContext *, void *, void *, void *,
                                 void *, void *, void *, const MetalReflexWarpParams *);
    void (*set_mode)(MetalReflexContext *, MetalReflexMode);
    bool (*observe_mv_async)(MetalReflexContext *, void *, void *, void *,
                             uint32_t, uint32_t, float, float, float, float,
                             bool);
    bool (*poll_observed_camera)(MetalReflexContext *, float *, float *);
    void (*feed_camera_observation)(MetalReflexContext *, float, float,
                                    float, float, double);
    void (*record_live_input)(MetalReflexContext *, float, float, double);
    void (*record_relative_delta)(MetalReflexContext *, double, double, double);
    void (*on_real_frame_observed)(MetalReflexContext *, float, float, double);
    bool (*compute_extrap_residual_warp)(MetalReflexContext *,
                                         const MetalReflexExtrapWarpInput *,
                                         MetalReflexWarpParams *);
    bool (*compute_continuous_warp)(MetalReflexContext *, double, double,
                                    uint32_t, uint32_t, float, float,
                                    MetalReflexWarpParams *);
    bool (*compute_lead_warp)(MetalReflexContext *, uint32_t, double,
                              uint32_t, uint32_t, float, float,
                              MetalReflexWarpParams *);
    void (*get_stats)(const MetalReflexContext *, MetalReflexStats *);
} ReflexApi;

static bool reflex_load(ReflexApi *api, const char *dylib_path) {
    memset(api, 0, sizeof(*api));
    void *lib = dlopen(dylib_path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "dlopen(%s): %s\n", dylib_path, dlerror());
        return false;
    }
#define LOAD(field, sym) do { \
        *(void **)(&api->field) = dlsym(lib, sym); \
        if (!api->field) { fprintf(stderr, "dlsym(%s) failed\n", sym); return false; } \
    } while (0)
    LOAD(create, "metal_reflex_create");
    LOAD(destroy, "metal_reflex_destroy");
    LOAD(sleep_fn, "metal_reflex_sleep");
    LOAD(mark_sim_start, "metal_reflex_mark_sim_start");
    LOAD(mark_sim_end, "metal_reflex_mark_sim_end");
    LOAD(attach_command_buffer, "metal_reflex_attach_command_buffer");
    LOAD(encode_frame_warp_ex, "metal_reflex_encode_frame_warp_ex");
    LOAD(encode_frame_warp_mv, "metal_reflex_encode_frame_warp_mv");
    LOAD(set_mode, "metal_reflex_set_mode");
    LOAD(observe_mv_async, "metal_reflex_observe_mv_async");
    LOAD(poll_observed_camera, "metal_reflex_poll_observed_camera");
    LOAD(feed_camera_observation, "metal_reflex_feed_camera_observation");
    LOAD(record_live_input, "metal_reflex_record_live_input");
    LOAD(record_relative_delta, "metal_reflex_record_relative_delta");
    LOAD(on_real_frame_observed, "metal_reflex_on_real_frame_observed");
    LOAD(compute_extrap_residual_warp, "metal_reflex_compute_extrap_residual_warp");
    LOAD(compute_continuous_warp, "metal_reflex_compute_continuous_warp");
    LOAD(compute_lead_warp, "metal_reflex_compute_lead_warp");
    LOAD(get_stats, "metal_reflex_get_stats");
#undef LOAD
    return true;
}
```

Compile the host with:

```sh
clang -O2 -Wall -Wextra -Werror -Iinclude host.c -ldl -o host
```

---

## 4. Objective-C direct-link example

```objc
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_reflex.h"

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return 1;
        id<MTLCommandQueue> queue = [device newCommandQueue];

        MetalReflexConfig cfg = {
            .max_frames_in_flight = 1,
            .safety_margin_ms = 0.75,
            .ema_alpha = 0.25,
            .enable_frame_warp = true,
            .target_fps = 0.0,
        };
        MetalReflexContext *reflex =
            metal_reflex_create((__bridge void *)device, &cfg);
        if (!reflex) return 2;
        metal_reflex_set_mode(reflex, METAL_REFLEX_MODE_ULTRA_LOW_LATENCY);

        const uint32_t W = 1920, H = 1080;
        MTLTextureDescriptor *td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:W height:H mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> color_in = [device newTextureWithDescriptor:td];
        id<MTLTexture> color_out = [device newTextureWithDescriptor:td];

        MTLTextureDescriptor *dd =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                               width:W height:H mipmapped:NO];
        dd.usage = MTLTextureUsageShaderRead;
        dd.storageMode = MTLStorageModeShared;
        id<MTLTexture> depth_in = [device newTextureWithDescriptor:dd];

        MTLTextureDescriptor *md =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float
                                                               width:W height:H mipmapped:NO];
        md.usage = MTLTextureUsageShaderRead;
        md.storageMode = MTLStorageModeShared;
        id<MTLTexture> mv_tex = [device newTextureWithDescriptor:md];

        for (int frame = 0; frame < 600; ++frame) {
            metal_reflex_sleep(reflex);
            metal_reflex_mark_sim_start(reflex);

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            /* Host renders the scene into color_in / depth_in here. */

            MetalReflexWarpParams wp;
            memset(&wp, 0, sizeof(wp));
            wp.width = W;
            wp.height = H;
            wp.delta_yaw_rad = 0.004f;
            wp.delta_pitch_rad = -0.001f;
            wp.fov_y_rad = 65.0f * (float)M_PI / 180.0f;
            wp.aspect = (float)W / (float)H;
            wp.depth_reversed_z = true;
            wp.near_plane = 0.1f;
            wp.far_plane = 100.0f;
            wp.auto_foreground_lock = true;   /* v0.9 automatic character lock */
            wp.mv_scale_x = 1.0f / (float)W;  /* v1.0 MV+Depth character-only */
            wp.mv_scale_y = 1.0f / (float)H;
            wp.fg_static_mv_max_px = 0.0f;    /* auto-derived from rotation */

            if (!metal_reflex_encode_frame_warp_mv(
                    reflex, (__bridge void *)cb,
                    (__bridge void *)color_in,
                    (__bridge void *)depth_in,
                    (__bridge void *)mv_tex,
                    NULL,
                    (__bridge void *)color_out, &wp)) {
                return 3;
            }

            metal_reflex_mark_sim_end(reflex);
            metal_reflex_attach_command_buffer(reflex, (__bridge void *)cb);
            [cb commit];
        }
        metal_reflex_destroy(reflex);
    }
    return 0;
}
```

```sh
clang -O2 -Wall -Wextra -Werror -fobjc-arc -Iinclude renderer.m \
  -Lbuild -lmetal_reflex -Wl,-rpath,@executable_path \
  -framework Foundation -framework Metal -o renderer
```

### Wine / Metal bridge notes

- The dylib contains both `x86_64` and `arm64` slices. An x86_64 host under Rosetta/Wine can `dlopen` the `x86_64` slice; native ARM64 wrappers get the `arm64` slice automatically.
- Keep one `MetalReflexContext` per Metal device; pass `id<MTLDevice>`, `id<MTLCommandBuffer>` and `id<MTLTexture>` handles as `void *` via `(__bridge void *)`.
- Call `metal_reflex_destroy` during device teardown after the command queue is drained.
- If the bridge uses a separate Win32 input thread, still call `metal_reflex_sleep` on the thread that samples input and submits the frame.
- Use `dlopen` with an explicit path (or `@rpath`) inside the wine prefix/bundle.

---

## 5. Rust FFI example

`Cargo.toml`:

```toml
[dependencies]
libloading = "0.8"
```

Struct layout matches `include/metal_reflex.h` exactly (`#[repr(C)]`). Use `u8` for C `bool` fields to keep ABI explicit.

```rust
use std::ffi::c_void;
use libloading::{Library, Symbol};

pub type MetalReflexMode = i32;
pub const MODE_OFF: MetalReflexMode = 0;
pub const MODE_ON: MetalReflexMode = 1;
pub const MODE_ON_PLUS_BOOST: MetalReflexMode = 2;
pub const MODE_ULTRA_LOW_LATENCY: MetalReflexMode = 3;

#[repr(C)]
pub struct MetalReflexContext {
    _private: [u8; 0],
}

#[repr(C)]
pub struct MetalReflexConfig {
    pub max_frames_in_flight: u32,
    pub safety_margin_ms: f64,
    pub ema_alpha: f64,
    pub enable_frame_warp: u8,
    pub target_fps: f64,
}

#[repr(C)]
pub struct MetalReflexWarpParams {
    pub width: u32,
    pub height: u32,
    pub delta_yaw_rad: f32,
    pub delta_pitch_rad: f32,
    pub fov_y_rad: f32,
    pub aspect: f32,
    pub delta_pos: [f32; 3],
    pub depth_reversed_z: u8,
    pub near_plane: f32,
    pub far_plane: f32,
    pub overscan_zoom: f32,
    pub auto_overscan: u8,
    pub max_overscan_zoom: f32,
    pub foreground_lock_depth_m: f32,
    pub auto_foreground_lock: u8,
    pub mv_scale_x: f32,
    pub mv_scale_y: f32,
    pub fg_static_mv_max_px: f32,
}

#[repr(C)]
pub struct MetalReflexExtrapWarpInput {
    pub width: u32,
    pub height: u32,
    pub fov_y_rad: f32,
    pub aspect: f32,
    pub alpha: f32,
    pub delta_yaw_rad: f32,
    pub delta_pitch_rad: f32,
    pub extrap_obs_yaw_rad: f32,
    pub extrap_obs_pitch_rad: f32,
    pub delta_pos: [f32; 3],
    pub extrap_obs_pos: [f32; 3],
    pub near_plane: f32,
    pub far_plane: f32,
    pub depth_reversed_z: u8,
    pub has_depth: u8,
    pub foreground_lock_depth_m: f32,
    pub max_overscan_zoom: f32,
    pub use_context_input: u8,
    pub frame_render_time_s: f64,
    pub present_time_s: f64,
}

#[repr(C)]
pub struct MetalReflexMfgWarpInput {
    pub width: u32,
    pub height: u32,
    pub fov_y_rad: f32,
    pub aspect: f32,
    pub interpolation_t: f32,
    pub delta_yaw_rad: f32,
    pub delta_pitch_rad: f32,
    pub delta_pos: [f32; 3],
    pub angular_vel_yaw_rad_s: f32,
    pub angular_vel_pitch_rad_s: f32,
    pub time_since_last_real_frame_s: f32,
    pub near_plane: f32,
    pub far_plane: f32,
    pub depth_reversed_z: u8,
    pub has_depth: u8,
}

#[repr(C)]
pub struct MetalReflexStats {
    pub ema_cpu_sim_ms: f64,
    pub ema_gpu_ms: f64,
    pub last_sleep_ms: f64,
    pub last_input_to_gpu_done_ms: f64,
    pub frames_paced: u64,
    pub frames_warped: u64,
    pub p90_cpu_sim_ms: f64,
    pub p90_gpu_ms: f64,
    pub last_input_to_submit_ms: f64,
    pub last_submit_to_gpu_done_ms: f64,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub p99_latency_ms: f64,
    pub min_latency_ms: f64,
    pub learned_gain_yaw: f32,
    pub learned_gain_pitch: f32,
    pub camera_gain_confidence: f32,
    pub mouse_rad_per_count_x: f32,
    pub mouse_rad_per_count_y: f32,
    pub mouse_calib_samples: u32,
    pub mouse_calib_locked: u8,
    pub current_overscan_zoom: f32,
    pub suggested_fg_lock_ndc: f32,
    pub suggested_fg_lock_depth_m: f32,
}

type CreateFn = unsafe extern "C" fn(*mut c_void, *const MetalReflexConfig) -> *mut MetalReflexContext;
type DestroyFn = unsafe extern "C" fn(*mut MetalReflexContext);
type VoidFn = unsafe extern "C" fn(*mut MetalReflexContext);
type AttachFn = unsafe extern "C" fn(*mut MetalReflexContext, *mut c_void);
type EncodeExFn = unsafe extern "C" fn(
    *mut MetalReflexContext, *mut c_void, *mut c_void, *mut c_void,
    *mut c_void, *mut c_void, *const MetalReflexWarpParams,
) -> bool;
type EncodeMvFn = unsafe extern "C" fn(
    *mut MetalReflexContext, *mut c_void, *mut c_void, *mut c_void,
    *mut c_void, *mut c_void, *mut c_void, *const MetalReflexWarpParams,
) -> bool;
type SetModeFn = unsafe extern "C" fn(*mut MetalReflexContext, MetalReflexMode);
type ExtrapResidualFn = unsafe extern "C" fn(
    *mut MetalReflexContext, *const MetalReflexExtrapWarpInput,
    *mut MetalReflexWarpParams,
) -> bool;
type GetStatsFn = unsafe extern "C" fn(*const MetalReflexContext, *mut MetalReflexStats);

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let lib = unsafe { Library::new("/path/to/build/libmetal_reflex.dylib")? };
    let create: Symbol<CreateFn> = unsafe { lib.get(b"metal_reflex_create\0")? };
    let destroy: Symbol<DestroyFn> = unsafe { lib.get(b"metal_reflex_destroy\0")? };
    let sleep_fn: Symbol<VoidFn> = unsafe { lib.get(b"metal_reflex_sleep\0")? };
    let mark_start: Symbol<VoidFn> = unsafe { lib.get(b"metal_reflex_mark_sim_start\0")? };
    let mark_end: Symbol<VoidFn> = unsafe { lib.get(b"metal_reflex_mark_sim_end\0")? };
    let attach: Symbol<AttachFn> = unsafe { lib.get(b"metal_reflex_attach_command_buffer\0")? };
    let encode_ex: Symbol<EncodeExFn> = unsafe { lib.get(b"metal_reflex_encode_frame_warp_ex\0")? };
    let encode_mv: Symbol<EncodeMvFn> = unsafe { lib.get(b"metal_reflex_encode_frame_warp_mv\0")? };
    let set_mode: Symbol<SetModeFn> = unsafe { lib.get(b"metal_reflex_set_mode\0")? };
    let extrap_residual: Symbol<ExtrapResidualFn> =
        unsafe { lib.get(b"metal_reflex_compute_extrap_residual_warp\0")? };
    let get_stats: Symbol<GetStatsFn> = unsafe { lib.get(b"metal_reflex_get_stats\0")? };

    let device: *mut c_void = std::ptr::null_mut(); // replace with real MTLDevice ptr
    if device.is_null() {
        return Err("no Metal device pointer".into());
    }

    let cfg = MetalReflexConfig {
        max_frames_in_flight: 1,
        safety_margin_ms: 0.75,
        ema_alpha: 0.25,
        enable_frame_warp: 1,
        target_fps: 0.0,
    };
    let ctx = unsafe { create(device, &cfg) };
    if ctx.is_null() {
        return Err("metal_reflex_create failed".into());
    }
    unsafe { set_mode(ctx, MODE_ULTRA_LOW_LATENCY) };

    let (w, h) = (1920u32, 1080u32);
    let fov_y = 65.0f32.to_radians();
    let aspect = w as f32 / h as f32;

    for _frame in 0..600 {
        unsafe { sleep_fn(ctx) };
        unsafe { mark_start(ctx) };

        let command_buf: *mut c_void = std::ptr::null_mut(); // replace
        let color_in: *mut c_void = std::ptr::null_mut();    // replace
        let depth_in: *mut c_void = std::ptr::null_mut();    // replace
        let mv_tex: *mut c_void = std::ptr::null_mut();      // replace (or null for depth-only)
        let color_out: *mut c_void = std::ptr::null_mut();   // replace
        if command_buf.is_null() || color_in.is_null() || color_out.is_null() {
            break;
        }

        let wp = MetalReflexWarpParams {
            width: w, height: h,
            delta_yaw_rad: 0.004, delta_pitch_rad: -0.001,
            fov_y_rad: fov_y, aspect,
            delta_pos: [0.02, -0.01, 0.01],
            depth_reversed_z: 1,
            near_plane: 0.1, far_plane: 100.0,
            overscan_zoom: 1.0, auto_overscan: 0, max_overscan_zoom: 0.0,
            foreground_lock_depth_m: 0.0,
            auto_foreground_lock: 1,
            mv_scale_x: 1.0 / w as f32,
            mv_scale_y: 1.0 / h as f32,
            fg_static_mv_max_px: 0.0,
        };
        let ok = unsafe {
            encode_mv(ctx, command_buf, color_in, depth_in, mv_tex,
                      std::ptr::null_mut(), color_out, &wp)
        };
        assert!(ok, "encode_frame_warp_mv failed");
        let _ = &encode_ex; // legacy depth-only encoder remains available

        // Coupled x10 extrapolated subframe: alpha = 0.1 * k.
        let xi = MetalReflexExtrapWarpInput {
            width: w, height: h, fov_y_rad: fov_y, aspect,
            alpha: 0.5,
            delta_yaw_rad: 0.0, delta_pitch_rad: 0.0,
            extrap_obs_yaw_rad: 0.01, extrap_obs_pitch_rad: 0.0,
            delta_pos: [0.0; 3], extrap_obs_pos: [0.0; 3],
            near_plane: 0.1, far_plane: 100.0,
            depth_reversed_z: 1, has_depth: 1,
            foreground_lock_depth_m: 0.0, max_overscan_zoom: 1.12,
            use_context_input: 1,
            frame_render_time_s: 0.0, present_time_s: 0.0167,
        };
        let mut xwp = std::mem::MaybeUninit::<MetalReflexWarpParams>::zeroed();
        let ok = unsafe { extrap_residual(ctx, &xi, xwp.as_mut_ptr()) };
        assert!(ok);
        let _xwp = unsafe { xwp.assume_init() };

        unsafe { mark_end(ctx) };
        unsafe { attach(ctx, command_buf) };
        // Host commits/presents command_buf and the extrapolated subframes.
    }

    let mut stats = std::mem::MaybeUninit::<MetalReflexStats>::zeroed();
    unsafe { get_stats(ctx, stats.as_mut_ptr()) };
    let stats = unsafe { stats.assume_init() };
    println!("p50={:.3} ms p95={:.3} ms p99={:.3} ms",
             stats.p50_latency_ms, stats.p95_latency_ms, stats.p99_latency_ms);

    unsafe { destroy(ctx) };
    drop(lib);
    Ok(())
}
```

---

## 6. Pairing with `libmetal_mfg.dylib` (metal-reflex v1.0)

### 6.1 Classic interpolation (`x4` residual warp)

For interpolated frames at factor `t`, the remaining camera motion is `(1 - t) * delta_since_last_real_frame`:

```c
bool warp_mfg_frame(MetalReflexContext *ctx,
                    void *mfg_cb, void *mfg_color, void *mfg_depth,
                    void *hud_tex, void *present_color,
                    uint32_t width, uint32_t height,
                    float fov_y_rad, float aspect,
                    float interpolation_t,
                    float latest_total_yaw_rad,
                    float latest_total_pitch_rad,
                    const float latest_total_pos[3],
                    float near_plane, float far_plane, bool reversed_z) {
    MetalReflexMfgWarpInput in;
    memset(&in, 0, sizeof(in));
    in.width = width; in.height = height;
    in.fov_y_rad = fov_y_rad; in.aspect = aspect;
    in.interpolation_t = interpolation_t;       /* 0.25, 0.50, 0.75 */
    in.delta_yaw_rad = latest_total_yaw_rad;    /* delta since last REAL frame */
    in.delta_pitch_rad = latest_total_pitch_rad;
    if (latest_total_pos) {
        in.delta_pos[0] = latest_total_pos[0];
        in.delta_pos[1] = latest_total_pos[1];
        in.delta_pos[2] = latest_total_pos[2];
    }
    in.near_plane = near_plane; in.far_plane = far_plane;
    in.depth_reversed_z = reversed_z;
    in.has_depth = (mfg_depth != NULL);

    MetalReflexWarpParams params;
    if (!metal_reflex_compute_mfg_residual_warp(&in, &params)) {
        return false;
    }
    params.auto_foreground_lock = true;  /* automatic character lock */
    /* v1.0 MV+Depth lock: set params.mv_scale_x/y + fg_static_mv_max_px and call
     * metal_reflex_encode_frame_warp_mv(..., mv_tex, ...) for road-tear-free lock. */
    return metal_reflex_encode_frame_warp_ex(
        ctx, mfg_cb, mfg_color, mfg_depth, hud_tex, present_color, &params);
}
```

### 6.2 Coupled `x10` zero-holdback extrapolation (30 → 300 FPS)

With `libmetal-mfg` zero-holdback extrapolation, the real frame `N` is shown at `t = 0` and each of the nine generated subframes predicts `alpha * extrap_obs` beyond it (`alpha = k / 10`). Instead of warping `(1 - t)`, compute the exact residual:

```text
residual = live_delta_since_real_N - alpha * extrap_obs
```

Rules:

- **Steady motion:** feed the real frame's observed camera delta as `extrap_obs_yaw_rad` / `extrap_obs_pitch_rad`; when `live_delta_since_real_N == alpha * extrap_obs`, the residual is `0.00000°` (no distortion).
- **Sudden stop / hard reversal:** live delta diverges from the extrapolation prediction and `metal_reflex_compute_extrap_residual_warp()` corrects it within one subframe (`3.333 ms` at 30 FPS → 300 FPS). Residuals are `tanh`-clamped to `±2.0°`.
- **Context-driven input:** set `use_context_input = true`, `frame_render_time_s` to the real frame render time, and `present_time_s` to the subframe present time. The helper integrates the calibrated live-input ring and timestamped relative-pointer ring over that interval. Record inputs with `metal_reflex_record_live_input()` and `metal_reflex_record_relative_delta()`.
- **Depth & foreground lock:** pass the generated frame's depth (`R32Float`, matching near/far/reversed-Z) and set `has_depth = true`; forwarded `foreground_lock_depth_m` and `auto_foreground_lock = true` keep a third-person character anchored on every subframe.
- **HUD:** pass `hud_tex` on every real and extrapolated frame; opaque HUD pixels stay bit-exact at 300 Hz.
- **Overscan:** the helper computes exact required overscan zoom for the corrected rotation (`max_overscan_zoom <= 1.25`), so residual corrections never reveal edge strips.
- **Pacing:** keep `metal_reflex_sleep` + `metal_reflex_attach_command_buffer` on the real-frame schedule (e.g. `target_fps = 30.0`). Present the nine extrapolated subframes at the 3.333 ms cadence generated by `libmetal-mfg`; encode each residual warp on its own command buffer before present.

### 6.3 Verified v1.0 results (Apple M4 Max, 1080p)

- **Test 17 — MV+Depth character-only lock on a continuous sloped road (`fg_lock_depth_m = 4.0 m`, `delta_yaw = 1.5°`):** depth-only road PSNR **20.93 dB** → MV+Depth **58.26 dB** across **470,918** transition-band pixels (`z ∈ [2, 6] m`); character interior mismatches **0 / 134,848**; character-to-background leaks **0**; GPU median **0.232 ms** (max **0.233 ms**), well under the `0.35 ms` budget.
- **Test 17 idle overscan release:** peak **1.0464×** → after `1.0 s` zero input **1.0000×** (stats **1.0000×**, monotonic).
- **Test 16 — automatic foreground lock:** `metal_reflex_measure_camera_from_mv` on a `2.0 m` central character over a `20.0 m` rotating background produced cutoff **2.4985 m**; encoding with `foreground_lock_depth_m = 0.0f` and `auto_foreground_lock = true` gave **0 / 182,299** interior mismatches, **0** background character leaks, background PSNR **57.57 dB**, GPU **0.207 ms**.
- **Test 14 — coupled `x10` extrapolation:** steady residual **0.00000°**, sudden-stop overshoot **0.01275°**, hard-reversal response **3.333 ms**, GPU residual + foreground lock **0.223 ms**, **0** interior mismatches, **0** leaks.
- **`make bench` x10 cadence:** subframe interval avg **3.341 ms** (min 3.132 / max 3.683 ms), GPU/warp median **0.093 ms** (max 0.106 ms), steady residual **0.00000°**, stop overshoot **0.01275°**, reversal response **3.333 ms**, max overscan **1.0261×**.

Exact captured outputs are recorded in [`docs/CHRONICLE.md`](CHRONICLE.md).
