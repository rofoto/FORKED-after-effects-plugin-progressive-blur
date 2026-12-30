# Progressive Blur - EffectCraft port (Linux/macOS/Windows)

Port of the After Effects **Progressive Blur** plugin in this repo to EffectCraft.

It implements the same Figma-style progressive blur: a variable blur that ramps
from sharp to soft along the line between two points.

This folder contains two pieces:

| Piece | What | GPU |
|---|---|---|
| `src/` (WASM plugin) | EffectCraft effect plugin (ABI 1, `ec_*`) you install into EffectCraft | CPU (WASM sandbox) |
| `gpu-runner/` | Standalone Linux GPU renderer using wgpu/Vulkan compute | **GPU (Vulkan/Metal/DX12 via wgpu)** |

## 1) EffectCraft WASM plugin (install into EffectCraft)

### Prerequisites

- Rust toolchain (`rustup`, `cargo`)
- `wasm32-unknown-unknown` target:

```bash
rustup target add wasm32-unknown-unknown
```

### Build

```bash
cd effectcraft-progressive-blur
cargo build --release --target wasm32-unknown-unknown
```

Output:

```
target/wasm32-unknown-unknown/release/progressive_blur.wasm
```

### Install

Option A — install script (builds + copies):

```bash
cd effectcraft-progressive-blur
./install.sh
```

Option B — manual copy:

```bash
mkdir -p ~/.config/effectcraft/Plug-ins
cp target/wasm32-unknown-unknown/release/progressive_blur.wasm \
  ~/.config/effectcraft/Plug-ins/progressive_blur.wasm
```

Option C — EffectCraft UI:

- **Effect > Install Effect Plug-in…** and select `progressive_blur.wasm`

Option D — CLI (session load):

```bash
effectcraft-cli exec effect.plugins.load '{"path": "/absolute/path/to/progressive_blur.wasm"}'
```

After install/restart it appears as **Effect > Blur & Sharpen > Progressive Blur**
(and in Effects & Presets). Parameters are keyframable like any EffectCraft effect.

### Controls

| Control | Meaning |
|---|---|
| Point 1 / Point 2 | Endpoints of the blur gradient (layer-relative points) |
| Point 1 / Point 2 Blur Radius | Blur radius at each point (px), 0-250 |
| Curve | Ramp shape: Linear / Ease In / Ease Out / Ease In Out / Exponential |
| Swap Points / Swap Amounts | Convenience toggles |

## 2) GPU runner (Linux GPU, wgpu/Vulkan)

A standalone GPU-accelerated runner that executes the same blur as a compute
shader on the GPU. This is the real Linux GPU path (verified on NVIDIA GTX 1060 / Vulkan).

### Prerequisites

- Rust toolchain (`cargo`)
- A working GPU driver + Vulkan loader (Linux: Vulkan ICD for your GPU, e.g. NVIDIA/AMD/Intel Mesa)

### Build / run

```bash
cd effectcraft-progressive-blur/gpu-runner
cargo run --release -- --input in.png --output out.png \
  --p1 0.5,0.2 --p2 0.5,0.8 --r1 0 --r2 50 --curve ease-in-out
```

Options:

```text
--input,  -i   Input image (png/jpg)
--output, -o   Output image
--p1 X,Y       Point 1 as normalized coords (0..1), default 0.5,0.2
--p2 X,Y       Point 2 as normalized coords (0..1), default 0.5,0.8
--r1 N         Radius at point 1 in pixels, default 0
--r2 N         Radius at point 2 in pixels, default 50
--curve NAME   linear | ease-in | ease-out | ease-in-out | exponential
```

The runner prints the selected GPU adapter (name/backend/type) and writes the output image.

## How it works (same as the AE plugin)

- Per-pixel radius: `R = lerp(R1, R2, curve(t))`, where `t` is the projection of the pixel onto P1→P2 clamped to 0..1.
- Blur convention: `sigma = R/2`.
- Gaussian approximation: 3 box-blur passes per axis (H,V,H,V,H,V). Each box is O(1)/pixel via a per-line prefix sum and two lookups; fractional box edges are interpolated (smooth gradient, no stepping bands).
- Alpha: processed in premultiplied space to avoid transparent-edge halos.

## GPU / Linux status

- The **WASM EffectCraft plugin** is CPU (portable). EffectCraft's WASM plugin ABI is sandboxed (no imports: no GPU/threads/fs), so a `.wasm` plugin cannot drive the GPU directly.
- The **`gpu-runner/`** is the real GPU implementation on Linux (wgpu compute, Vulkan). The WGSL kernel is in `gpu-runner/src/progressive_blur.wgsl` (reference copy: `gpu/progressive_blur.wgsl`).
- The original AE GPU path is Metal (`../FPB_Core.h`, `../FPB_Metal.h`).
- For true in-app EffectCraft GPU acceleration on Linux, this kernel needs to be integrated as a native/built-in engine effect (Rust + wgpu), not as a WASM plugin.

## Limitations / TODO

- WASM plugin: no buffer expansion/spill past layer bounds (AE expands the buffer; WASM plugin processes in place). CPU/single-threaded.
- GPU runner: serial per-line prefix scan (thread 0) — correct and GPU-parallel across lines/eval, but the scan itself should be upgraded to a parallel workgroup/subgroup scan for max throughput.
- GPU runner: no bounds-expansion/spill yet; CLI-only (not yet packaged as a reusable library/engine module).
- Swap Points/Amounts are checkboxes (toggles) rather than AE one-shot buttons.

## Source layout

- `src/lib.rs` — EffectCraft WASM plugin (ABI 1)
- `install.sh` — build + install WASM plugin to `~/.config/effectcraft/Plug-ins/`
- `gpu-runner/` — standalone Linux GPU (wgpu/Vulkan) runner + WGSL compute shader
- `gpu/progressive_blur.wgsl` — WGSL kernel reference
- `../FPB_Core.h`, `../FPB_Metal.h` — original AE CPU/Metal implementation (reference)
