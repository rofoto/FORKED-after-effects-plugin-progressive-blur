// Progressive Blur - WGSL compute reference (GPU path for Linux/Vulkan/Metal via wgpu).
//
// This is a mechanical translation of the Metal kernels in ../../FPB_Core.h.
// It is NOT used by the EffectCraft WASM plugin (WASM sandbox has no GPU access);
// it is the reference for integrating this effect as a GPU-accelerated built-in
// in an engine that uses wgpu (EffectCraft's renderer) or any Vulkan/WebGPU host.
//
// Algorithm is identical to the CPU/WASM port:
//   - per-pixel radius from projection onto P1->P2 with curve easing
//   - 3 box-blur passes per axis (H,V,H,V,H,V)
//   - per-line prefix sum (scan) + O(1) fractional box lookups
//   - premultiplied RGBA f32
//
// Dispatch model (same as Metal):
//   fpb_load:  one thread per pixel
//   fpb_pass:  one workgroup per line (scan + evaluate), 6 times
//   fpb_store: one thread per pixel
//
// NOTE: This is a reference/starting point. A real integration should wire
// bind groups, pick workgroup sizes per device limits, and handle the
// padded/spill buffer the same way the AE plugin does (see FPB_Metal.h).

struct FPBParams {
    width: i32,
    height: i32,
    src_pitch: i32,
    dst_pitch: i32,
    axis: i32,
    in_off_x: i32,
    in_off_y: i32,
    in_w: i32,
    in_h: i32,
    out_off_x: i32,
    out_off_y: i32,
    out_w: i32,
    out_h: i32,
    premultiply: i32,
    curve: i32,
    origin_x: f32,
    origin_y: f32,
    p1x: f32,
    p1y: f32,
    p2x: f32,
    p2y: f32,
    r1: f32,
    r2: f32,
};

@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> prefix: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: FPBParams;

fn fpb_curve(c: i32, t: f32) -> f32 {
    let u = 1.0 - t;
    switch c {
        case 1: { return t * t * t; }
        case 2: { return 1.0 - u * u * u; }
        case 3: {
            if (t < 0.5) { return 4.0 * t * t * t; }
            return 1.0 - 4.0 * u * u * u;
        }
        case 4: { return (exp2(10.0 * t) - 1.0) / 1023.0; }
        default: { return t; }
    }
}

fn fpb_box_radius(pos: vec2<f32>) -> f32 {
    let a = vec2<f32>(p.p1x, p.p1y);
    let d = vec2<f32>(p.p2x, p.p2y) - a;
    let dd = dot(d, d);
    var t = 0.0;
    if (dd > 1e-6) {
        t = clamp(dot(pos - a, d) / dd, 0.0, 1.0);
    }
    t = fpb_curve(p.curve, t);
    let sigma = 0.5 * mix(p.r1, p.r2, t);
    return sqrt(sigma * sigma + 0.25) - 0.5;
}

fn p_at(base: u32, k: i32, len: i32) -> vec4<f32> {
    let idx = clamp(k, 0, len);
    return prefix[base + u32(idx)];
}

fn fpb_box(line_base: u32, len: i32, i: i32, r: f32) -> vec4<f32> {
    let ri = i32(floor(r));
    let f = r - f32(ri);
    let inner = p_at(line_base, i + ri + 1, len) - p_at(line_base, i - ri, len);
    let outer = p_at(line_base, i + ri + 2, len) - p_at(line_base, i - ri - 1, len);
    return (inner * (1.0 - f) + outer * f) / (f32(2 * ri + 1) + 2.0 * f);
}

// Load: pad outside layer with transparent, premultiply if needed.
// Bindings for load/store differ (see FPB_Metal.h); shown here as a template.
@compute @workgroup_size(16, 16)
fn fpb_load(@builtin(global_invocation_id) g: vec3<u32>) {
    if (i32(g.x) >= p.width || i32(g.y) >= p.height) { return; }
    let sx = i32(g.x) - p.in_off_x;
    let sy = i32(g.y) - p.in_off_y;
    var c = vec4<f32>(0.0);
    if (sx >= 0 && sy >= 0 && sx < p.in_w && sy < p.in_h) {
        c = src[u32(sy) * u32(p.src_pitch) + u32(sx)];
    }
    if (p.premultiply != 0) {
        c = vec4<f32>(c.xyz * c.w, c.w);
    }
    dst[g.y * u32(p.width) + g.x] = c;
}

// Pass: one workgroup per line. This reference shows the per-line logic;
// a production version should use subgroup scans (like the Metal simd_prefix_*)
// or a workgroup scan for the prefix sum. The simple two-phase version below
// is correct but uses global-memory prefix written by a single-thread scan
// per line (fine for modest sizes; replace with a parallel scan for perf).
@compute @workgroup_size(256)
fn fpb_pass(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let line = i32(wg.x);
    let tid = i32(lid.x);
    let horizontal = p.axis == 0;
    let len = select(p.height, p.width, horizontal);
    let lines = select(p.width, p.height, horizontal);
    if (line >= lines) { return; }

    let step = select(p.width, 1, horizontal);
    let base = select(line, line * p.width, horizontal);
    let pbase = u32(line) * u32(len + 1);

    // Phase 1: prefix sum (serial per line in this reference; parallelize with subgroup scan).
    if (tid == 0) {
        prefix[pbase] = vec4<f32>(0.0);
        var acc = vec4<f32>(0.0);
        for (var i: i32 = 0; i < len; i = i + 1) {
            let idx = u32(base + i * step);
            acc = acc + src[idx];
            prefix[pbase + u32(i + 1)] = acc;
        }
    }
    workgroupBarrier();
    storageBarrier();

    // Phase 2: evaluate box per pixel.
    for (var i: i32 = tid; i < len; i = i + 256) {
        let pos = select(vec2<f32>(f32(line), f32(i)), vec2<f32>(f32(i), f32(line)), horizontal);
        let r = fpb_box_radius(pos + vec2<f32>(p.origin_x, p.origin_y));
        let src_idx = u32(base + i * step);
        var outv: vec4<f32>;
        if (r < 1e-3) {
            outv = src[src_idx];
        } else {
            outv = fpb_box(pbase, len, i, r);
        }
        dst[src_idx] = outv;
    }
}

@compute @workgroup_size(16, 16)
fn fpb_store(@builtin(global_invocation_id) g: vec3<u32>) {
    if (i32(g.x) >= p.out_w || i32(g.y) >= p.out_h) { return; }
    var c = src[(g.y + u32(p.out_off_y)) * u32(p.width) + g.x + u32(p.out_off_x)];
    if (p.premultiply != 0) {
        if (c.w > 1e-6) { c = vec4<f32>(c.xyz / c.w, c.w); }
        else { c = vec4<f32>(0.0); }
    }
    dst[g.y * u32(p.dst_pitch) + g.x] = c;
}
