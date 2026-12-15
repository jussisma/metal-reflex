# Integration Guide — `libmetal_reflex.dylib`

This guide shows copy-pasteable integration for native Metal renderers and Wine/Metal bridges. The library exposes a pure C ABI in [`include/metal_reflex.h`](../include/metal_reflex.h), ships as a universal binary (`x86_64` + `arm64`), and embeds the MSL 3.2 warp shader (frame warp + v0.5 MV camera estimator) so no external `.metal` file is needed at runtime.

## 1. Build artifact

```sh
make clean && make test
lipo -info build/libmetal_reflex.dylib
# Architectures in the fat file: build/libmetal_reflex.dylib are: x86_64 arm64
```

The artifact is `build/libmetal_reflex.dylib`. It depends only on `Foundation` and `Metal`. The embedded shader is generated into `build/reflex_shader_embed.h` and compiled into the dylib.

## 2. Frame-loop contract (all languages)

```text
Real frame:
  1. metal_reflex_sleep(ctx)                  // right BEFORE sampling input; paces 1-in-flight + target_fps
  2. metal_reflex_mark_sim_start(ctx)
  3. sample input, run simulation/game logic
  4. encode scene render -> color_in, depth_in, hud_tex
  5. optional: metal_reflex_encode_frame_warp_ex(...)  // late latch, right before present
  6. metal_reflex_mark_sim_end(ctx)
  7. metal_reflex_attach_command_buffer(ctx, cb)       // before commit; attaches signal event + stats hook
  8. [cb commit]; present
```

Late-latch note: for the tightest result, sample input/late camera pose as late as possible, encode the scene, then encode the warp (`metal_reflex_encode_frame_warp_ex`) into the same command buffer after the scene render and before `present`. The warp pass reads `color_in`, optional `depth_in` (`R32Float` NDC depth), optional `ui_tex` (HUD), and writes `color_out`. Use distinct source/destination textures (ping-pong or drawable texture) to avoid read/write hazards.

v0.5 note: for calibrated automatic warping, feed observed camera rotation with `metal_reflex_feed_camera_observation()`, record timestamped live input with `metal_reflex_record_live_input()`, and replace manual `delta_yaw_rad`/`delta_pitch_rad` with `metal_reflex_compute_continuous_warp()` for **both** intermediate (`t = 0.25/0.50/0.75`) and real (`t = 1.0`) frames. See section 7.

### Textures and parameters

- `color_in` / `color_out`: `id<MTLTexture>` (e.g. `RGBA8Unorm`/`BGRA8Unorm`), `width × height`.
- `depth_in`: optional `id<MTLTexture>` in `MTLPixelFormatR32Float`, layout matching `params->depth_reversed_z`, `near_plane`, `far_plane`. Pass `NULL` for pure rotational warp.
- `ui_tex`: optional HUD texture sampled 1:1 at output pixel coordinates after the warp. Opaque pixels (`alpha = 1`) are forwarded bit-exactly.
- `MetalReflexWarpParams.delta_yaw_rad` / `delta_pitch_rad`: camera rotation since the rendered frame was sampled, using `p_old = R_y(yaw) * R_x(pitch) * p_new + delta_pos`.
- `delta_pos[3]`: translation delta in old-camera space (`+x` right, `+y` down, `+z` forward).

### Threading/lifecycle

- Create one `MetalReflexContext` per `MTLDevice`/renderer. Internal state is mutex-protected.
- Call `metal_reflex_sleep` on the render thread; encode warps in command-buffer submission order.
- Keep the context alive until all command buffers have completed, then call `metal_reflex_destroy`.
- `metal_reflex_attach_command_buffer` must be called before `[cb commit]`.

---

## 3. C example — `dlopen` integration (no link-time dependency)

Suitable for an engine host, a plugin, or a Wine/Metal bridge that receives opaque Metal pointers from its Objective-C/Metal layer.

```c
#include <dlfcn.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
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
    void (*set_mode)(MetalReflexContext *, MetalReflexMode);
    bool (*compute_mfg_residual_warp)(const MetalReflexMfgWarpInput *,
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
#define LOAD(sym) do { \
        *(void **)(&api->sym) = dlsym(lib, "metal_reflex_" #sym); \
        if (!api->sym) { fprintf(stderr, "dlsym(%s) failed\n", #sym); return false; } \
    } while (0)
    LOAD(create);
    LOAD(destroy);
    *(void **)(&api->sleep_fn) = dlsym(lib, "metal_reflex_sleep");
    if (!api->sleep_fn) return false;
    LOAD(mark_sim_start);
    LOAD(mark_sim_end);
    LOAD(attach_command_buffer);
    LOAD(encode_frame_warp_ex);
    LOAD(set_mode);
    LOAD(compute_mfg_residual_warp);
    LOAD(get_stats);
#undef LOAD
    return true;
}

/* Metal objects are produced by the host/bridge as opaque pointers:
 *   void *device      = (__bridge void *)mtl_device;
 *   void *command_buf = (__bridge void *)frame_command_buffer;
 *   void *color_in, *depth_in, *hud_tex, *color_out = (__bridge void *)id<MTLTexture>;
 */
bool render_one_frame(ReflexApi *api, MetalReflexContext *ctx,
                      void *command_buf, void *color_in, void *depth_in,
                      void *hud_tex, void *color_out,
                      uint32_t width, uint32_t height,
                      double fov_y_rad, float delta_yaw_rad, float delta_pitch_rad) {
    // 1) Sleep right before input sampling (Reflex 1).
    api->sleep_fn(ctx);
    api->mark_sim_start(ctx);

    // 2) Sample input, simulate, encode scene into *color_in / *depth_in / *hud_tex
    //    using command_buf (host renderer code).

    // 3) Late-latch warp right before present (Reflex 2).
    MetalReflexWarpParams wp;
    memset(&wp, 0, sizeof(wp));
    wp.width = width;
    wp.height = height;
    wp.delta_yaw_rad = delta_yaw_rad;
    wp.delta_pitch_rad = delta_pitch_rad;
    wp.fov_y_rad = (float)fov_y_rad;
    wp.aspect = (float)width / (float)height;
    wp.delta_pos[0] = wp.delta_pos[1] = wp.delta_pos[2] = 0.0f;
    // For depth-aware warp: set depth_in, depth_reversed_z, near_plane, far_plane,
    // and non-zero delta_pos as needed. depth_in may be NULL for rotational warp.
    if (!api->encode_frame_warp_ex(ctx, command_buf, color_in, depth_in,
                                   hud_tex, color_out, &wp)) {
        return false;
    }

    api->mark_sim_end(ctx);
    api->attach_command_buffer(ctx, command_buf);
    // Host commits command_buf (with present encoded) and presents.
    return true;
}

int main(void) {
    ReflexApi api;
    if (!reflex_load(&api, "./build/libmetal_reflex.dylib")) return 1;

    void *device = /* get MTLDevice from Metal bridge */ NULL;
    if (!device) {
        fprintf(stderr, "no Metal device\n");
        return 2;
    }

    MetalReflexConfig cfg = {
        .max_frames_in_flight = 1,
        .safety_margin_ms = 0.75,
        .ema_alpha = 0.25,
        .enable_frame_warp = true,
        .target_fps = 60.0, /* 0.0 = uncapped */
    };
    MetalReflexContext *ctx = api.create(device, &cfg);
    if (!ctx) return 3;
    api.set_mode(ctx, METAL_REFLEX_MODE_ON); /* OFF / ON / ON_PLUS_BOOST */

    /* ... per-frame calls to render_one_frame(...) ... */

    MetalReflexStats st;
    api.get_stats(ctx, &st);
    printf("p50=%.3f ms p95=%.3f ms p99=%.3f ms\n",
           st.p50_latency_ms, st.p95_latency_ms, st.p99_latency_ms);
    api.destroy(ctx);
    return 0;
}
```

Compile (C host; Metal pointers supplied externally):

```sh
clang -O2 -Wall -Wextra -Werror -Iinclude host.c -ldl -o host
```

If the bridge host is Objective-C and wants direct linking instead, see the next section.

---

## 4. Objective-C example — direct linking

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
        metal_reflex_set_mode(reflex, METAL_REFLEX_MODE_ON_PLUS_BOOST);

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

        MTLTextureDescriptor *ud =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:W height:H mipmapped:NO];
        ud.usage = MTLTextureUsageShaderRead;
        ud.storageMode = MTLStorageModeShared;
        id<MTLTexture> hud_tex = [device newTextureWithDescriptor:ud];

        for (int frame = 0; frame < 600; ++frame) {
            // Reflex 1: sleep before input sampling.
            metal_reflex_sleep(reflex);
            metal_reflex_mark_sim_start(reflex);

            // Sample input / simulate / compute latest late camera delta.
            float delta_yaw = 0.004f;    // radians since scene render
            float delta_pitch = -0.001f;
            float delta_pos[3] = { 0.02f, -0.01f, 0.01f };

            id<MTLCommandBuffer> cb = [queue commandBuffer];

            // Host renderer encodes its scene into color_in / depth_in, updates hud_tex.
            // (Example: render scene pass into color_in and depth_in.)

            MetalReflexWarpParams wp;
            memset(&wp, 0, sizeof(wp));
            wp.width = W;
            wp.height = H;
            wp.delta_yaw_rad = delta_yaw;
            wp.delta_pitch_rad = delta_pitch;
            wp.fov_y_rad = 65.0f * (float)M_PI / 180.0f;
            wp.aspect = (float)W / (float)H;
            wp.delta_pos[0] = delta_pos[0];
            wp.delta_pos[1] = delta_pos[1];
            wp.delta_pos[2] = delta_pos[2];
            wp.depth_reversed_z = true;   // match your projection matrix
            wp.near_plane = 0.1f;
            wp.far_plane = 100.0f;

            if (!metal_reflex_encode_frame_warp_ex(
                    reflex, (__bridge void *)cb,
                    (__bridge void *)color_in,
                    (__bridge void *)depth_in,
                    (__bridge void *)hud_tex,
                    (__bridge void *)color_out, &wp)) {
                return 3;
            }

            metal_reflex_mark_sim_end(reflex);
            metal_reflex_attach_command_buffer(reflex, (__bridge void *)cb);
            // If color_out is a drawable texture: [cb presentDrawable:drawable];
            [cb commit];
            // For a low-latency display loop, wait for next frame or use CAMetalLayer drawable.
        }
        metal_reflex_destroy(reflex);
    }
    return 0;
}
```

Compile and link directly:

```sh
clang -O2 -Wall -Wextra -Werror -fobjc-arc -Iinclude game.m \
  -Lbuild -lmetal_reflex -Wl,-rpath,@executable_path \
  -framework Foundation -framework Metal -o game
```

For an installed dylib outside the executable directory, use `-Wl,-rpath,/path/to/lib` or place `libmetal_reflex.dylib` next to the executable/bundle and keep `@executable_path` (or `@loader_path`) in the rpath.

### Wine / Metal bridge notes

- The dylib contains both `x86_64` and `arm64` slices. An x86_64 Windows game under Rosetta / a Wine-Metal bridge can `dlopen` the `x86_64` slice; native ARM64 macOS wrappers get the `arm64` slice automatically.
- Keep one `MetalReflexContext` per Metal device; pass the bridge's `id<MTLDevice>`, `id<MTLCommandBuffer>` and `id<MTLTexture>` handles as `void *` (bridge casts with `(__bridge void *)`).
- Create the context after the Metal device is ready; call `metal_reflex_destroy` during device teardown after the command queue is drained.
- If the bridge uses a separate Win32 input thread, still call `metal_reflex_sleep` on the thread that samples input and submits the frame so the sleep directly delays input sampling.
- Use `dlopen` with an explicit path (or `@rpath`) inside the Wine prefix/bundle; do not rely on system search paths for a bundled dylib.

---

## 5. Rust FFI example — `dlopen` with `libloading` (or direct link)

`Cargo.toml`:

```toml
[dependencies]
libloading = "0.8"
```

Struct layout matches `include/metal_reflex.h` exactly (`#[repr(C)]`). Use `u8` for C `bool`/`_Bool` fields to keep ABI explicit.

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
    pub enable_frame_warp: u8, // C bool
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
    pub depth_reversed_z: u8, // C bool
    pub near_plane: f32,
    pub far_plane: f32,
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
    pub depth_reversed_z: u8, // C bool
    pub has_depth: u8,        // C bool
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
}

type CreateFn = unsafe extern "C" fn(*mut c_void, *const MetalReflexConfig) -> *mut MetalReflexContext;
type DestroyFn = unsafe extern "C" fn(*mut MetalReflexContext);
type VoiceFn = unsafe extern "C" fn(*mut MetalReflexContext);
type AttachFn = unsafe extern "C" fn(*mut MetalReflexContext, *mut c_void);
type EncodeExFn = unsafe extern "C" fn(
    *mut MetalReflexContext, *mut c_void, *mut c_void, *mut c_void,
    *mut c_void, *mut c_void, *const MetalReflexWarpParams,
) -> bool;
type SetModeFn = unsafe extern "C" fn(*mut MetalReflexContext, MetalReflexMode);
type MfgResidualFn = unsafe extern "C" fn(
    *const MetalReflexMfgWarpInput, *mut MetalReflexWarpParams,
) -> bool;
type GetStatsFn = unsafe extern "C" fn(*const MetalReflexContext, *mut MetalReflexStats);

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // dlopen the universal dylib (or use direct linking; see below).
    let lib = unsafe { Library::new("/path/to/build/libmetal_reflex.dylib")? };
    let create: Symbol<CreateFn> = unsafe { lib.get(b"metal_reflex_create\0")? };
    let destroy: Symbol<DestroyFn> = unsafe { lib.get(b"metal_reflex_destroy\0")? };
    let sleep_fn: Symbol<VoiceFn> = unsafe { lib.get(b"metal_reflex_sleep\0")? };
    let mark_start: Symbol<VoiceFn> = unsafe { lib.get(b"metal_reflex_mark_sim_start\0")? };
    let mark_end: Symbol<VoiceFn> = unsafe { lib.get(b"metal_reflex_mark_sim_end\0")? };
    let attach: Symbol<AttachFn> = unsafe { lib.get(b"metal_reflex_attach_command_buffer\0")? };
    let encode_ex: Symbol<EncodeExFn> = unsafe { lib.get(b"metal_reflex_encode_frame_warp_ex\0")? };
    let set_mode: Symbol<SetModeFn> = unsafe { lib.get(b"metal_reflex_set_mode\0")? };
    let mfg_residual: Symbol<MfgResidualFn> =
        unsafe { lib.get(b"metal_reflex_compute_mfg_residual_warp\0")? };
    let get_stats: Symbol<GetStatsFn> = unsafe { lib.get(b"metal_reflex_get_stats\0")? };

    // Metal handles come from your bridge / objc2-metal / metal-rs as raw pointers.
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
    unsafe { set_mode(ctx, MODE_ON_PLUS_BOOST) };

    let (w, h) = (1920u32, 1080u32);
    let fov_y = 65.0f32.to_radians();
    let aspect = w as f32 / h as f32;

    for _frame in 0..600 {
        unsafe { sleep_fn(ctx) };
        unsafe { mark_start(ctx) };

        // Bridge/renderer: sample input, render scene into color_in/depth_in/hud_tex,
        // and create command_buf (MTLCommandBuffer*). All are *mut c_void.
        let command_buf: *mut c_void = std::ptr::null_mut(); // replace
        let color_in: *mut c_void = std::ptr::null_mut();    // replace
        let depth_in: *mut c_void = std::ptr::null_mut();    // null => rotational only
        let hud_tex: *mut c_void = std::ptr::null_mut();     // null => no HUD overlay
        let color_out: *mut c_void = std::ptr::null_mut();   // replace
        if command_buf.is_null() || color_in.is_null() || color_out.is_null() {
            break; // placeholder for compileability; omit in real renderer
        }

        let wp = MetalReflexWarpParams {
            width: w,
            height: h,
            delta_yaw_rad: 0.004,
            delta_pitch_rad: -0.001,
            fov_y_rad: fov_y,
            aspect,
            delta_pos: [0.02, -0.01, 0.01],
            depth_reversed_z: 1,
            near_plane: 0.1,
            far_plane: 100.0,
        };
        let ok = unsafe {
            encode_ex(ctx, command_buf, color_in, depth_in, hud_tex, color_out, &wp)
        };
        assert!(ok, "encode_frame_warp_ex failed");

        // MFG intermediate helper (optional):
        let mfg = MetalReflexMfgWarpInput {
            width: w,
            height: h,
            fov_y_rad: fov_y,
            aspect,
            interpolation_t: 0.25,
            delta_yaw_rad: 0.016,
            delta_pitch_rad: -0.004,
            delta_pos: [0.08, -0.04, 0.04],
            angular_vel_yaw_rad_s: 0.0,
            angular_vel_pitch_rad_s: 0.0,
            time_since_last_real_frame_s: 0.0,
            near_plane: 0.1,
            far_plane: 100.0,
            depth_reversed_z: 1,
            has_depth: 1,
        };
        let mut residual = std::mem::MaybeUninit::<MetalReflexWarpParams>::zeroed();
        let ok = unsafe { mfg_residual(&mfg, residual.as_mut_ptr()) };
        assert!(ok);
        let _residual = unsafe { residual.assume_init() }; // pass to encode_ex for the MFG frame

        unsafe { mark_end(ctx) };
        unsafe { attach(ctx, command_buf) };
        // Bridge commits/presents command_buf here.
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

### Direct linking alternative (Rust)

Instead of `libloading`, declare the extern symbols and let the linker resolve them:

```rust
#[link(name = "metal_reflex")]
extern "C" {
    fn metal_reflex_create(device: *mut c_void,
                           config: *const MetalReflexConfig) -> *mut MetalReflexContext;
    fn metal_reflex_destroy(ctx: *mut MetalReflexContext);
    fn metal_reflex_sleep(ctx: *mut MetalReflexContext);
    fn metal_reflex_mark_sim_start(ctx: *mut MetalReflexContext);
    fn metal_reflex_mark_sim_end(ctx: *mut MetalReflexContext);
    fn metal_reflex_attach_command_buffer(ctx: *mut MetalReflexContext, cb: *mut c_void);
    fn metal_reflex_encode_frame_warp_ex(
        ctx: *mut MetalReflexContext, cb: *mut c_void, color_in: *mut c_void,
        depth_in: *mut c_void, ui_tex: *mut c_void, color_out: *mut c_void,
        params: *const MetalReflexWarpParams) -> bool;
    fn metal_reflex_set_mode(ctx: *mut MetalReflexContext, mode: MetalReflexMode);
    fn metal_reflex_compute_mfg_residual_warp(
        input: *const MetalReflexMfgWarpInput, out: *mut MetalReflexWarpParams) -> bool;
    fn metal_reflex_get_stats(ctx: *const MetalReflexContext, out: *mut MetalReflexStats);
}
```

Point the linker at the library with either a `build.rs`:

```rust
fn main() {
    println!("cargo:rustc-link-search=native=/path/to/metal-reflex/build");
    println!("cargo:rustc-link-arg=-Wl,-rpath,/path/to/metal-reflex/build");
}
```

or `RUSTFLAGS="-L /path/to/metal-reflex/build -l dylib=metal_reflex"`. The same ABI declarations work with `unsafe extern "C"` blocks under newer Rust editions.

---

## 6. Pairing with `libmetal_mfg.dylib`

`metal_reflex_compute_mfg_residual_warp()` is intentionally independent of the MFG implementation. Load/pair `libmetal_mfg.dylib` alongside `libmetal_reflex.dylib` (same `dlopen` or direct-link pattern) and use this pipeline:

```text
Real frame at 30 FPS (paced by Reflex 1 target_fps = 30.0):
  metal_reflex_sleep(ctx)                 // 1-in-flight event wait + 30 FPS cadence sleep
  mark_sim_start
  render real frame -> real_color, real_depth, hud_tex
  (optional normal Reflex 2 warp for late camera delta)
  attach_command_buffer(ctx, real_cb)
  commit / present

Between real frames, at 120 Hz slots (t = 0.25, 0.50, 0.75 for x4):
  libmetal_mfg_generate(t, ...) -> mfg_color, optional mfg_depth
  metal_reflex_compute_mfg_residual_warp(mfg_input, &params)
      mfg_input: latest total camera delta since last real frame,
                 interpolation_t = t,
                 has_depth = (mfg_depth != NULL), near/far/reversed_z
      residual = (1 - t) * delta
  metal_reflex_encode_frame_warp_ex(ctx, mfg_cb,
                                    mfg_color, mfg_depth, hud_tex,
                                    present_color, &params)
  commit / present
```

### C helper

```c
#include "metal_reflex.h"
#include <string.h>

bool warp_mfg_frame(MetalReflexContext *ctx,
                    void *mfg_cb,
                    void *mfg_color,
                    void *mfg_depth,   /* NULL => rotational residual warp */
                    void *hud_tex,     /* NULL => no HUD overlay */
                    void *present_color,
                    uint32_t width, uint32_t height,
                    float fov_y_rad, float aspect,
                    float interpolation_t,
                    float latest_total_yaw_rad,
                    float latest_total_pitch_rad,
                    const float latest_total_pos[3],
                    float near_plane, float far_plane, bool reversed_z) {
    MetalReflexMfgWarpInput in;
    memset(&in, 0, sizeof(in));
    in.width = width;
    in.height = height;
    in.fov_y_rad = fov_y_rad;
    in.aspect = aspect;
    in.interpolation_t = interpolation_t;       /* 0.25, 0.50, 0.75 */
    in.delta_yaw_rad = latest_total_yaw_rad;    /* delta since last REAL frame */
    in.delta_pitch_rad = latest_total_pitch_rad;
    if (latest_total_pos) {
        in.delta_pos[0] = latest_total_pos[0];
        in.delta_pos[1] = latest_total_pos[1];
        in.delta_pos[2] = latest_total_pos[2];
    }
    in.near_plane = near_plane;
    in.far_plane = far_plane;
    in.depth_reversed_z = reversed_z;
    in.has_depth = (mfg_depth != NULL);

    MetalReflexWarpParams params;
    if (!metal_reflex_compute_mfg_residual_warp(&in, &params)) {
        return false; /* invalid FOV/dimensions/depth planes/non-finite delta */
    }
    return metal_reflex_encode_frame_warp_ex(
        ctx, mfg_cb, mfg_color, mfg_depth, hud_tex, present_color, &params);
}
```

### Integration rules

- **Pass the camera delta since the last real frame** as `MetalReflexMfgWarpInput` fields. The helper multiplies by `1 - t`; do not pre-scale it yourself. For x4 cadence: `t = 0.25` → residual 0.75×, `t = 0.50` → 0.50×, `t = 0.75` → 0.25×.
- **Use the latest latched input**, including any input received while the MFG frame was being generated. If only angular velocity is known, fill `angular_vel_yaw_rad_s`, `angular_vel_pitch_rad_s`, and `time_since_last_real_frame_s > 0`; the helper derives yaw/pitch deltas and still scales translation by `1 - t`.
- **Depth, if available, must be the generated frame's depth** (`R32Float`, matching near/far/reversed-Z). Without depth, pass `has_depth = false` and `mfg_depth = NULL`; the residual warp is rotational only.
- **HUD is composited on every intermediate frame** by passing `hud_tex` to `_ex`; the 1:1 post-warp read keeps the HUD bit-exact at 120 Hz just as at 30 Hz.
- **Encoding order:** ensure `libmetal_mfg` has produced/encoded the generated colour/depth before the warp in the same command buffer (or an earlier committed buffer with a wait/synchronization). The warp is a single compute dispatch appended before present.
- **Pacing:** keep Reflex 1's `metal_reflex_sleep` + `attach_command_buffer` on the real frame schedule (e.g. `target_fps = 30.0` for a 30 → 120 x4 cadence). Intermediate present slots are driven by the MFG/present cadence; call `metal_reflex_compute_mfg_residual_warp` + `_ex` at each slot. If you also want the 1-in-flight event cap on intermediate command buffers, attach them too, but budget for the 120 Hz present interval.
- **Validation:** the v0.4 GPU test verifies exactly this x4 cadence on Apple M4 Max: real frames paced at ~33.71 ms, all three intermediate `t` values, HUD `0 mismatches`, per-warp GPU median 0.134–0.189 ms (<0.25 ms), PSNR 54.9–55.5 dB. See `docs/CHRONICLE.md`.

---

## 7. v0.5 — Live Auto-Calibration, GPU MV Estimation & Continuous Warp

v0.5 resolves the v0.4 field finding that a hardcoded angular gain + intermediate-only warping causes camera jitter. The complete live loop is:

```text
Input polling thread / high-frequency callback (250-1000 Hz):
  metal_reflex_record_live_input(ctx, input_x, input_y, now_s);

Render thread (real frame):
  1. metal_reflex_sleep(ctx)                  // mode ULTRA_LOW_LATENCY forces 1-in-flight, 0.35 ms margin
  2. metal_reflex_mark_sim_start(ctx)
  3. sample input, render scene -> color_in, depth_in, mv_tex, hud_tex
  4. encode async MV estimate into the SAME command buffer (non-blocking):
       metal_reflex_observe_mv_async(ctx, cb, mv_tex, depth_in, W, H,
                                     1.0f / W, 1.0f / H,
                                     fov_y_rad, aspect, depth_reversed_z);
  5. compute continuous late-latch warp for this real frame (t = 1.0):
       metal_reflex_compute_continuous_warp(ctx, frame_render_time_s,
                                            present_time_s, W, H,
                                            fov_y_rad, aspect, &wp);
       metal_reflex_encode_frame_warp_ex(ctx, cb, color_in, depth_in,
                                         hud_tex, color_out, &wp);
  6. metal_reflex_mark_sim_end(ctx)
  7. metal_reflex_attach_command_buffer(ctx, cb)
  8. commit + present

Next frame / after GPU completion:
  float obs_yaw, obs_pitch;
  if (metal_reflex_poll_observed_camera(ctx, &obs_yaw, &obs_pitch)) {
      metal_reflex_feed_camera_observation(ctx, latest_input_x, latest_input_y,
                                           obs_yaw, obs_pitch, frame_dt_s);
  }

Each intermediate MFG frame at t = 0.25 / 0.50 / 0.75:
  metal_reflex_compute_continuous_warp(ctx, frame_render_time_s,
                                       present_time_s, W, H,
                                       fov_y_rad, aspect, &wp);
  metal_reflex_encode_frame_warp_ex(ctx, mfg_cb, mfg_color, mfg_depth,
                                    hud_tex, present_color, &wp);
  commit + present
```

### 7.1 Motion-vector texture contract

`mv_tex` is an `RG32Float` (or `RG16Float`) texture the engine writes while rendering the frame:

- `mv_tex.xy = previous_uv - current_uv` in the engine's units.
- `mv_scale_x`, `mv_scale_y` convert that raw value to normalized UV shift. For pixel-space motion vectors, pass `1.0f / width`, `1.0f / height`. To flip a forward-vector (`current - previous`) convention, pass negative scales (`-1.0f / width`, `-1.0f / height`).
- Optional `optional_depth_tex`: `R32Float` NDC depth of the current frame; set `depth_reversed_z` to match the renderer. `NULL` disables near-foreground rejection and relies on trimmed-mean outlier rejection alone.
- The kernel samples a fixed 32 × 18 background grid and returns the trimmed mean UV shift plus FOV-exact per-sample rotation, recovering yaw/pitch at 2.5° / -1.5° with 0.00 % error and ~0.018–0.033 ms median GPU at 1080p on M4 Max (0.0325 ms in the final capture).

Prefer the **non-blocking** path on a live render thread:

```c
// Encode into the frame command buffer before commit (never stalls the CPU):
bool ok = metal_reflex_observe_mv_async(
    ctx, command_buf, mv_tex, optional_depth_tex,
    width, height,
    mv_scale_x, mv_scale_y,
    fov_y_rad, aspect, depth_reversed_z);

// Later, non-blocking poll (returns true only when a new result is ready):
float measured_yaw = 0.0f, measured_pitch = 0.0f;
if (metal_reflex_poll_observed_camera(ctx, &measured_yaw, &measured_pitch)) {
    metal_reflex_feed_camera_observation(
        ctx, last_input_x, last_input_y,
        measured_yaw, measured_pitch, frame_dt_s);
}
```

For offline tests or renderers that can tolerate a sync point, use the synchronous helper instead:

```c
id<MTLCommandBuffer> cb = [queue commandBuffer]; // fresh, committed & waited by helper
float yaw = 0.0f, pitch = 0.0f;
if (!metal_reflex_measure_camera_from_mv(
        ctx, (__bridge void *)cb, (__bridge void *)mv_tex,
        (__bridge void *)depth_tex, width, height,
        1.0f / (float)width, 1.0f / (float)height,
        fov_y_rad, aspect, true, &yaw, &pitch)) {
    // fall back to engine camera delta or skip calibration this frame
}
```

### 7.2 Online calibration & continuous warp rules

- **Feed observations only when input is active and camera rotation is coherent.** `metal_reflex_feed_camera_observation()` internally ignores `|input| <= 0.08`, zero-rotation menus (`< 0.05 rad/s`), camera-cut spikes (`> 20 rad/s`), and innovation outliers (`> max(0.6 * |learned_gain|, 0.75 rad/s)`). Signs are learned automatically: inverted X produces negative `learned_gain_yaw` (e.g. `-2.40 rad/s` per unit input).
- **`camera_gain_confidence` gates warping.** It starts at 0 and rises by `0.15 * (1 - conf)` per coherent frame; until calibrated, `metal_reflex_compute_continuous_warp()` returns exactly zero rotation (no earthquake). Confidence is exposed in `MetalReflexStats` together with `learned_gain_yaw` and `learned_gain_pitch`.
- **Record live input at 250–1000 Hz** with `metal_reflex_record_live_input(ctx, ix, iy, now_s)` using a monotonic clock (e.g. `CACurrentMediaTime()`). Timestamps must be non-decreasing; the 512-entry ring drops oldest samples when full.
- **Use the same continuous warp call for every present slot.** `metal_reflex_compute_continuous_warp()` integrates learned angular velocity over `[frame_render_time_s, present_time_s]` and applies smooth `tanh` saturation at `±3.5 degrees`, scaled by confidence. For MFG intermediate frames pass their own later `present_time_s` (`frame_render_time_s + t * frame_period`); for the real frame pass its present time (`t = 1.0`). The angle is strictly monotonic in present time with zero backward steps, eliminating intermediate/real-frame step discontinuities.
- **`ULTRA_LOW_LATENCY` mode:** `metal_reflex_set_mode(ctx, METAL_REFLEX_MODE_ULTRA_LOW_LATENCY)` forces `max_frames_in_flight = 1`, sets a 0.35 ms safety margin (tightening toward 0.18 ms during bursts), and uses `max(EMA, p90)` pacing for the lowest possible input-to-photon latency.

### 7.3 Rust FFI additions (v0.5)

```rust
type MeasureMvFn = unsafe extern "C" fn(
    *mut MetalReflexContext, *mut c_void, *mut c_void, *mut c_void,
    u32, u32, f32, f32, f32, f32, u8, *mut f32, *mut f32,
) -> bool;
type ObserveMvAsyncFn = unsafe extern "C" fn(
    *mut MetalReflexContext, *mut c_void, *mut c_void, *mut c_void,
    u32, u32, f32, f32, f32, f32, u8,
) -> bool;
type PollObservedCameraFn =
    unsafe extern "C" fn(*mut MetalReflexContext, *mut f32, *mut f32) -> bool;
type FeedObservationFn = unsafe extern "C" fn(
    *mut MetalReflexContext, f32, f32, f32, f32, f64,
);
type RecordLiveInputFn =
    unsafe extern "C" fn(*mut MetalReflexContext, f32, f32, f64);
type ComputeContinuousWarpFn = unsafe extern "C" fn(
    *mut MetalReflexContext, f64, f64, u32, u32, f32, f32,
    *mut MetalReflexWarpParams,
) -> bool;
```

Symbols: `metal_reflex_measure_camera_from_mv`, `metal_reflex_observe_mv_async`, `metal_reflex_poll_observed_camera`, `metal_reflex_feed_camera_observation`, `metal_reflex_record_live_input`, `metal_reflex_compute_continuous_warp`.

### 7.4 v0.5 validation (Apple M4 Max)

`make test` Test 9 verifies the GPU MV estimator at 1080p with a stationary central foreground occluder: median **0.0325 ms** (0.018–0.033 ms across runs), yaw **2.500°** / pitch **-1.500°** with **0.00 % error**, and async observe+poll error **0.00 %**. Test 10 verifies 20-frame online calibration from inverted-X sensitivity (`-2.4 rad/s` yaw, `+1.6 rad/s` pitch) with camera-cut and menu outlier frames: learned **-2.4010 / +1.6002** (0.04 % / 0.01 % error, confidence **0.946**), and continuous warp at `t = 0.25/0.50/0.75/1.0` produces **0 backward steps** and **max jitter 0.00000°**. `ULTRA_LOW_LATENCY` p50 is **2.224 ms** vs `ON` **3.439 ms** in the mode trial. Exact captured outputs are in [`docs/CHRONICLE.md`](CHRONICLE.md).
