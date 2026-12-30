use bytemuck::{Pod, Zeroable};
use std::path::PathBuf;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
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
}

struct Config {
    input: PathBuf,
    output: PathBuf,
    p1x: f32,
    p1y: f32,
    r1: f32,
    p2x: f32,
    p2y: f32,
    r2: f32,
    curve: i32,
}

fn parse_args() -> Result<Config, String> {
    let mut args = std::env::args().skip(1);
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut p1x = 0.5f32;
    let mut p1y = 0.2f32;
    let mut r1 = 0.0f32;
    let mut p2x = 0.5f32;
    let mut p2y = 0.8f32;
    let mut r2 = 50.0f32;
    let mut curve = 0i32;

    while let Some(a) = args.next() {
        match a.as_str() {
            "--input" | "-i" => input = args.next().map(PathBuf::from),
            "--output" | "-o" => output = args.next().map(PathBuf::from),
            "--p1" => {
                let v = args.next().ok_or("--p1 needs x,y")?;
                let (x, y) = parse_pair(&v)?;
                p1x = x; p1y = y;
            }
            "--p2" => {
                let v = args.next().ok_or("--p2 needs x,y")?;
                let (x, y) = parse_pair(&v)?;
                p2x = x; p2y = y;
            }
            "--r1" => r1 = args.next().ok_or("--r1 needs value")?.parse().map_err(|e| format!("{e}"))?,
            "--r2" => r2 = args.next().ok_or("--r2 needs value")?.parse().map_err(|e| format!("{e}"))?,
            "--curve" => {
                let v = args.next().ok_or("--curve needs value")?;
                curve = match v.to_lowercase().as_str() {
                    "linear" | "0" => 0,
                    "ease-in" | "easein" | "1" => 1,
                    "ease-out" | "easeout" | "2" => 2,
                    "ease-in-out" | "easeinout" | "3" => 3,
                    "exponential" | "expo" | "4" => 4,
                    _ => return Err(format!("unknown curve: {v}")),
                };
            }
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other => return Err(format!("unknown arg: {other}")),
        }
    }

    Ok(Config {
        input: input.ok_or("missing --input")?,
        output: output.ok_or("missing --output")?,
        p1x, p1y, r1, p2x, p2y, r2, curve,
    })
}

fn parse_pair(s: &str) -> Result<(f32, f32), String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 2 {
        return Err(format!("expected x,y got {s}"));
    }
    let x = parts[0].trim().parse::<f32>().map_err(|e| format!("{e}"))?;
    let y = parts[1].trim().parse::<f32>().map_err(|e| format!("{e}"))?;
    Ok((x, y))
}

fn print_help() {
    eprintln!(
        "progressive-blur-gpu - GPU (wgpu/Vulkan) progressive blur\n\n\
         Usage:\n  progressive-blur-gpu --input in.png --output out.png [options]\n\n\
         Options:\n\
         \x20 --p1 X,Y        Point 1 as normalized coords (0..1), default 0.5,0.2\n\
         \x20 --p2 X,Y        Point 2 as normalized coords (0..1), default 0.5,0.8\n\
         \x20 --r1 N          Radius at point 1 in pixels, default 0\n\
         \x20 --r2 N          Radius at point 2 in pixels, default 50\n\
         \x20 --curve NAME    linear|ease-in|ease-out|ease-in-out|exponential (default linear)\n"
    );
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}\n");
            print_help();
            std::process::exit(2);
        }
    };

    if let Err(e) = run(cfg) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(cfg: Config) -> Result<(), String> {
    let img = image::open(&cfg.input).map_err(|e| format!("open input: {e}"))?.to_rgba8();
    let (width, height) = img.dimensions();
    let w = width as i32;
    let h = height as i32;
    println!("input: {}x{} ({})", width, height, cfg.input.display());

    // Convert to premultiplied RGBA f32 (matches plugin/engine contract).
    let mut pixels: Vec<[f32; 4]> = Vec::with_capacity((width * height) as usize);
    for p in img.pixels() {
        let a = p[3] as f32 / 255.0;
        let r = (p[0] as f32 / 255.0) * a;
        let g = (p[1] as f32 / 255.0) * a;
        let b = (p[2] as f32 / 255.0) * a;
        pixels.push([r, g, b, a]);
    }

    // Resolve normalized points to pixel coords.
    let p1x = cfg.p1x * width as f32;
    let p1y = cfg.p1y * height as f32;
    let p2x = cfg.p2x * width as f32;
    let p2y = cfg.p2y * height as f32;

    let out_pixels = pollster::block_on(run_gpu(&pixels, w, h, p1x, p1y, cfg.r1, p2x, p2y, cfg.r2, cfg.curve))?;

    // Unpremultiply and write.
    let mut out = image::RgbaImage::new(width, height);
    for (i, px) in out_pixels.iter().enumerate() {
        let a = px[3].clamp(0.0, 1.0);
        let (r, g, b) = if a > 1e-6 {
            ((px[0] / a).clamp(0.0, 1.0), (px[1] / a).clamp(0.0, 1.0), (px[2] / a).clamp(0.0, 1.0))
        } else {
            (0.0, 0.0, 0.0)
        };
        let x = (i as u32) % width;
        let y = (i as u32) / width;
        out.put_pixel(x, y, image::Rgba([
            (r * 255.0 + 0.5) as u8,
            (g * 255.0 + 0.5) as u8,
            (b * 255.0 + 0.5) as u8,
            (a * 255.0 + 0.5) as u8,
        ]));
    }
    out.save(&cfg.output).map_err(|e| format!("save output: {e}"))?;
    println!("wrote {}", cfg.output.display());
    Ok(())
}

async fn run_gpu(
    pixels: &[[f32; 4]],
    width: i32,
    height: i32,
    p1x: f32,
    p1y: f32,
    r1: f32,
    p2x: f32,
    p2y: f32,
    r2: f32,
    curve: i32,
) -> Result<Vec<[f32; 4]>, String> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .ok_or("no suitable GPU adapter found (need Vulkan/Metal/DX12)")?;

    let info = adapter.get_info();
    println!("gpu: {} ({:?}, {:?})", info.name, info.backend, info.device_type);

    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("progressive-blur"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )
        .await
        .map_err(|e| format!("request_device: {e}"))?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("progressive-blur shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("progressive_blur.wgsl").into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("blur bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry { // src
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry { // dst
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry { // prefix
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry { // params
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("blur pl"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("blur pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("blur_pass"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let pixel_bytes: &[u8] = bytemuck::cast_slice(pixels);
    let buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("buf_a"),
        contents: pixel_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
    });
    let buf_b = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("buf_b"),
        size: pixel_bytes.len() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // Prefix buffer: max(horizontal, vertical) requirement.
    let h_count = (height as u64) * ((width as u64) + 1); // horizontal: lines=height, len=width
    let v_count = (width as u64) * ((height as u64) + 1);  // vertical: lines=width, len=height
    let prefix_elems = h_count.max(v_count);
    let prefix_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prefix"),
        size: prefix_elems * 16, // vec4<f32>
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });

    // 6 passes (H,V,H,V,H,V) = 3 iterations. We ping-pong A<->B and keep result in A.
    let mut src_is_a = true;
    let iterations = 3;
    for _iter in 0..iterations {
        for axis in [0i32, 1i32] {
            let params = Params {
                width,
                height,
                axis,
                premultiply: 0,
                curve,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
                p1x,
                p1y,
                p2x,
                p2y,
                r1,
                r2,
                origin_x: 0.0,
                origin_y: 0.0,
            };
            let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

            let (src, dst) = if src_is_a { (&buf_a, &buf_b) } else { (&buf_b, &buf_a) };
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("blur bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: dst.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: prefix_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: params_buf.as_entire_binding() },
                ],
            });

            let lines = if axis == 0 { height as u32 } else { width as u32 };
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("blur enc") });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("blur pass"), timestamp_writes: None });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(lines, 1, 1); // one workgroup per line
            }
            queue.submit(Some(encoder.finish()));
            src_is_a = !src_is_a;
        }
    }

    // Result is in A if src_is_a is true.
    let result_buf = if src_is_a { &buf_a } else { &buf_b };

    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: pixel_bytes.len() as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback enc") });
    encoder.copy_buffer_to_buffer(result_buf, 0, &readback, 0, pixel_bytes.len() as u64);
    queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |v| { let _ = tx.send(v); });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().map_err(|_| "map_async channel closed".to_string())?
        .map_err(|e| format!("map_async: {e}"))?;

    let data = slice.get_mapped_range();
    let out: Vec<[f32; 4]> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    readback.unmap();
    Ok(out)
}
