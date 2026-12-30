struct Params {
    width: i32,
    height: i32,
    axis: i32,
    premultiply: i32,
    curve: i32,
    _pad0: i32,
    _pad1: i32,
    _pad2: i32,
    p1x: f32,
    p1y: f32,
    p2x: f32,
    p2y: f32,
    r1: f32,
    r2: f32,
    origin_x: f32,
    origin_y: f32,
};

@group(0) @binding(0) var<storage, read> src_buf: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> prefix_buf: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: Params;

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

fn box_radius(pos: vec2<f32>) -> f32 {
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
    return prefix_buf[base + u32(idx)];
}

fn box_sample(line_base: u32, len: i32, i: i32, r: f32) -> vec4<f32> {
    let ri = i32(floor(r));
    let f = r - f32(ri);
    let inner = p_at(line_base, i + ri + 1, len) - p_at(line_base, i - ri, len);
    let outer = p_at(line_base, i + ri + 2, len) - p_at(line_base, i - ri - 1, len);
    return (inner * (1.0 - f) + outer * f) / (f32(2 * ri + 1) + 2.0 * f);
}

// One workgroup per line. Phase 1: serial prefix sum (thread 0). Phase 2: parallel box eval.
// This runs on the GPU (wgpu/Vulkan on Linux). The scan is serial per line but lines run as
// parallel workgroups and the evaluation is fully parallel across threads.
@compute @workgroup_size(256)
fn blur_pass(@builtin(workgroup_id) wg: vec3<u32>,
             @builtin(local_invocation_id) lid: vec3<u32>) {
    let line = i32(wg.x);
    let tid = i32(lid.x);
    let horizontal = p.axis == 0;
    let len = select(p.height, p.width, horizontal);
    let lines_count = select(p.width, p.height, horizontal);
    if (line >= lines_count) { return; }

    let step = select(p.width, 1, horizontal);
    let base = select(line, line * p.width, horizontal);
    let pbase = u32(line) * u32(len + 1);

    // Phase 1: prefix sum. Serial per line (thread 0) - simple and correct.
    // TODO: replace with parallel workgroup/subgroup scan for max throughput.
    if (tid == 0) {
        prefix_buf[pbase] = vec4<f32>(0.0);
        var acc = vec4<f32>(0.0);
        for (var i: i32 = 0; i < len; i = i + 1) {
            let idx = u32(base + i * step);
            acc = acc + src_buf[idx];
            prefix_buf[pbase + u32(i + 1)] = acc;
        }
    }
    workgroupBarrier();
    storageBarrier();

    // Phase 2: parallel box evaluation.
    for (var i: i32 = tid; i < len; i = i + 256) {
        let pos = select(vec2<f32>(f32(line), f32(i)), vec2<f32>(f32(i), f32(line)), horizontal);
        let r = box_radius(pos + vec2<f32>(p.origin_x, p.origin_y));
        let src_idx = u32(base + i * step);
        var outv: vec4<f32>;
        if (r < 1e-3) {
            outv = src_buf[src_idx];
        } else {
            outv = box_sample(pbase, len, i, r);
        }
        dst_buf[src_idx] = outv;
    }
}
