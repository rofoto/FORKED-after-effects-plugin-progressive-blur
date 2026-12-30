//! Progressive Blur - EffectCraft WASM effect plugin (ABI 1).
//!
//! Port of the "Progressive Blur" After Effects plugin (Figma-style gradient blur).
//! Original AE plugin: Metal GPU + CPU (FPB_Core.h / ProgressiveBlur.mm).
//! This port targets EffectCraft's WebAssembly effect plugin ABI (ec_*).
//!
//! What it does
//!   A variable blur that ramps from sharp to soft along the line between two
//!   points. Radius R = lerp(R1, R2, curve(t)), where t is the pixel's
//!   projection onto P1->P2 clamped to 0..1. sigma = R/2 (same convention as
//!   the original / Figma). Outside the P1->P2 segment the radius holds constant.
//!
//! Algorithm (faithful to FPB_Core.h)
//!   Gaussian approximated by 3 box-blur passes per axis (H,V,H,V,H,V).
//!   Each box pass is O(1) per pixel regardless of radius: build a prefix sum of
//!   the line, then evaluate the box as two lookups. Box edges are interpolated
//!   for fractional radii so the gradient is smooth (no stepping bands).
//!   Pixels are premultiplied RGBA f32 (EffectCraft contract) - blurred directly
//!   in premultiplied space to avoid transparent-edge halos.
//!
//! GPU / Linux note
//!   The EffectCraft WASM plugin sandbox has no GPU/import access, so this plugin
//!   renders on CPU (portable: Linux/macOS/Windows, desktop/CLI). The original
//!   AE version accelerated the same algorithm with Metal on macOS. For real GPU
//!   acceleration on Linux, this algorithm maps 1:1 to a compute shader (the
//!   Metal kernel in FPB_Core.h is the reference): one workgroup per line,
//!   prefix-sum (scan) then O(1) box evaluation. That kernel can be translated to
//!   WGSL/Vulkan compute for an EffectCraft engine/built-in effect or a native
//!   host integration.
//!
//! Limitation vs the AE version
//!   The AE plugin expands the output buffer so blur spills past the layer bounds.
//!   A WASM effect plugin processes the provided layer buffer in place and cannot
//!   expand it, so blur is clamped to the layer edge.

use std::cell::RefCell;

const MANIFEST: &str = r#"{
  "api": 1,
  "id": "org.blacklap.progressive-blur",
  "name": "Progressive Blur",
  "category": "Blur & Sharpen",
  "version": "0.1.0",
  "author": "ported from zwukong/after-effects-plugin-progressive-blur",
  "description": "Figma-style progressive blur: ramps from sharp to soft along a line between two points. Port of the AE Progressive Blur plugin.",
  "params": [
    {"id": "point1", "name": "Point 1", "type": "point", "default": [0.5, 0.2]},
    {"id": "radius1", "name": "Point 1 Blur Radius", "type": "slider", "default": 0.0, "min": 0.0, "max": 250.0, "sliderMax": 100.0, "decimals": 1},
    {"id": "point2", "name": "Point 2", "type": "point", "default": [0.5, 0.8]},
    {"id": "radius2", "name": "Point 2 Blur Radius", "type": "slider", "default": 50.0, "min": 0.0, "max": 250.0, "sliderMax": 100.0, "decimals": 1},
    {"id": "curve", "name": "Curve", "type": "popup", "options": ["Linear", "Ease In", "Ease Out", "Ease In Out", "Exponential"], "default": 0},
    {"id": "swapPoints", "name": "Swap Points", "type": "checkbox", "default": false},
    {"id": "swapAmounts", "name": "Swap Amounts", "type": "checkbox", "default": false}
  ]
}"#;

const ITERATIONS: usize = 3; // box passes per axis (matches original)

#[derive(Clone, Copy, Debug)]
enum Curve {
    Linear,
    EaseIn,
    EaseOut,
    EaseInOut,
    Exponential,
}

impl Curve {
    fn from_index(i: i32) -> Self {
        match i {
            1 => Self::EaseIn,
            2 => Self::EaseOut,
            3 => Self::EaseInOut,
            4 => Self::Exponential,
            _ => Self::Linear,
        }
    }

    #[inline(always)]
    fn eval(self, t: f32) -> f32 {
        let u = 1.0 - t;
        match self {
            Self::Linear => t,
            Self::EaseIn => t * t * t,
            Self::EaseOut => 1.0 - u * u * u,
            Self::EaseInOut => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - 4.0 * u * u * u
                }
            }
            Self::Exponential => (exp2f(10.0 * t) - 1.0) / 1023.0,
        }
    }
}

#[inline(always)]
fn exp2f(x: f32) -> f32 {
    // 2^x; available in core via intrinsic-like impl on f32 in std, but we use std.
    x.exp2()
}

#[inline(always)]
fn clamp01(x: f32) -> f32 {
    if x < 0.0 { 0.0 } else if x > 1.0 { 1.0 } else { x }
}

#[inline(always)]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[derive(Clone, Copy)]
struct Params {
    p1x: f32,
    p1y: f32,
    p2x: f32,
    p2y: f32,
    r1: f32,
    r2: f32,
    curve: Curve,
}

impl Params {
    #[inline(always)]
    fn box_radius(&self, x: f32, y: f32) -> f32 {
        let dx = self.p2x - self.p1x;
        let dy = self.p2y - self.p1y;
        let dd = dx * dx + dy * dy;
        let t = if dd > 1e-6 {
            clamp01(((x - self.p1x) * dx + (y - self.p1y) * dy) / dd)
        } else {
            0.0
        };
        let t = self.curve.eval(t);
        let sigma = 0.5 * lerp(self.r1, self.r2, t);
        // 3 box blurs of radius r have variance r*(r+1) -> solve for target sigma.
        (sigma * sigma + 0.25).sqrt() - 0.5
    }
}

#[inline(always)]
fn px_add(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

#[inline(always)]
fn px_sub(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}

#[inline(always)]
fn px_scale(a: [f32; 4], s: f32) -> [f32; 4] {
    [a[0] * s, a[1] * s, a[2] * s, a[3] * s]
}

#[inline(always)]
fn px_lerp(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t,
    ]
}

// P = exclusive prefix of the line (len+1 entries), P[0]=0, P[k]=sum(0..k-1).
// Fractional box: lerp between box(ri) and box(ri+1), normalised by weight.
#[inline(always)]
fn box_sample(prefix: &[[f32; 4]], len: usize, i: isize, r: f32) -> [f32; 4] {
    let ri = r.floor() as isize;
    let f = r - (ri as f32);
    let len_i = len as isize;

    let at = |k: isize| -> [f32; 4] {
        let idx = if k < 0 {
            0usize
        } else if k > len_i {
            len
        } else {
            k as usize
        };
        prefix[idx]
    };

    let inner = px_sub(at(i + ri + 1), at(i - ri));
    let outer = px_sub(at(i + ri + 2), at(i - ri - 1));
    let blended = px_lerp(inner, outer, f);
    let weight = ((2 * ri + 1) as f32) + 2.0 * f;
    px_scale(blended, 1.0 / weight)
}

// One box pass along an axis. horizontal=true => rows, false => columns.
// `src`/`dst` are width*height RGBA buffers.
fn pass_axis(
    params: &Params,
    src: &[[f32; 4]],
    dst: &mut [[f32; 4]],
    width: usize,
    height: usize,
    horizontal: bool,
    prefix: &mut Vec<[f32; 4]>,
) {
    let (len, lines) = if horizontal { (width, height) } else { (height, width) };
    prefix.clear();
    prefix.resize(len + 1, [0.0; 4]);

    for line in 0..lines {
        // Build prefix sum P[0]=0, P[i+1]=sum of first i+1 samples.
        let mut acc = [0.0f32; 4];
        prefix[0] = acc;
        for i in 0..len {
            let (x, y) = if horizontal { (i, line) } else { (line, i) };
            let v = src[y * width + x];
            acc = px_add(acc, v);
            prefix[i + 1] = acc;
        }

        // Evaluate variable-radius box for each pixel on this line.
        for i in 0..len {
            let (x, y) = if horizontal { (i, line) } else { (line, i) };
            let r = params.box_radius(x as f32, y as f32);
            let out = if r < 1e-3 {
                // r~0: copy exactly (prefix-sum differences carry float noise).
                let (sx, sy) = (x, y);
                src[sy * width + sx]
            } else {
                box_sample(prefix.as_slice(), len, i as isize, r)
            };
            dst[y * width + x] = out;
        }
    }
}

fn blur(params: &Params, buf: &mut [[f32; 4]], tmp: &mut [[f32; 4]], width: usize, height: usize) {
    let mut prefix: Vec<[f32; 4]> = Vec::with_capacity(width.max(height) + 1);
    for _ in 0..ITERATIONS {
        pass_axis(params, buf, tmp, width, height, true, &mut prefix);
        pass_axis(params, tmp, buf, width, height, false, &mut prefix);
    }
}

thread_local! {
    static PARAM_BUF: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    static WORK_A: RefCell<Vec<[f32; 4]>> = const { RefCell::new(Vec::new()) };
    static WORK_B: RefCell<Vec<[f32; 4]>> = const { RefCell::new(Vec::new()) };
}

#[unsafe(no_mangle)]
pub extern "C" fn ec_api_version() -> i32 {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn ec_manifest_ptr() -> i32 {
    MANIFEST.as_ptr() as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn ec_manifest_len() -> i32 {
    MANIFEST.len() as i32
}

/// Reusable, 8-byte-aligned buffer for the host to write params + pixels into.
#[unsafe(no_mangle)]
pub extern "C" fn ec_alloc(bytes: i32) -> i32 {
    PARAM_BUF.with(|b| {
        let mut b = b.borrow_mut();
        let words = (bytes.max(0) as usize).div_ceil(8);
        if b.len() < words {
            b.resize(words, 0);
        }
        b.as_mut_ptr() as i32
    })
}

/// # Safety
/// Host passes pointers into the buffer returned by `ec_alloc`.
/// Layout: `params` is `nparams` f64s, followed by `pixels` as width*height RGBA f32s
/// (premultiplied, row-major) - but per ABI the host passes separate pointers (params, pixels)
/// into that same allocation; we follow the reference example's signature/usage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ec_render(
    pixels: i32,
    width: i32,
    height: i32,
    params: i32,
    nparams: i32,
    _time: f64,
    scale: f64,
) -> i32 {
    if width <= 0 || height <= 0 || nparams < 9 {
        return 1;
    }
    let w = width as usize;
    let h = height as usize;
    let count = match w.checked_mul(h) {
        Some(n) => n,
        None => return 2,
    };

    let p = unsafe { std::slice::from_raw_parts(params as *const f64, nparams as usize) };
    let px = unsafe { std::slice::from_raw_parts_mut(pixels as *mut [f32; 4], count) };

    // Manifest order: point1(x,y), radius1, point2(x,y), radius2, curve, swapPoints, swapAmounts
    let mut p1x = p[0] as f32;
    let mut p1y = p[1] as f32;
    let mut r1 = p[2] as f32;
    let mut p2x = p[3] as f32;
    let mut p2y = p[4] as f32;
    let mut r2 = p[5] as f32;
    let curve = Curve::from_index(p[6].round() as i32);
    let swap_points = p[7] != 0.0;
    let swap_amounts = p[8] != 0.0;

    if swap_points {
        std::mem::swap(&mut p1x, &mut p2x);
        std::mem::swap(&mut p1y, &mut p2y);
    }
    if swap_amounts {
        std::mem::swap(&mut r1, &mut r2);
    }

    // Radii are in "layer pixel" units from the UI; scale to buffer pixels for
    // correct preview at reduced resolution (scale = buffer pixels per layer pixel).
    let s = (scale as f32).max(0.0);
    r1 *= s;
    r2 *= s;

    // Nothing to do.
    if r1 <= 0.0 && r2 <= 0.0 {
        return 0;
    }

    let params = Params { p1x, p1y, p2x, p2y, r1, r2, curve };

    // Ping-pong buffers for the 6-pass box blur.
    let result = WORK_A.with(|a| {
        WORK_B.with(|b| {
            let mut a = a.borrow_mut();
            let mut b = b.borrow_mut();
            if a.len() != count {
                a.clear();
                a.resize(count, [0.0; 4]);
            }
            if b.len() != count {
                b.clear();
                b.resize(count, [0.0; 4]);
            }
            a.copy_from_slice(px);
            // Run blur: reads/writes a and b; ends with result in a.
            blur(&params, &mut a[..], &mut b[..], w, h);
            // copy back
            px.copy_from_slice(&a);
            0i32
        })
    });

    result
}
