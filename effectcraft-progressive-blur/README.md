# Progressive Blur - EffectCraft plugin (Linux/macOS/Windows)

This is a port of the After Effects **Progressive Blur** plugin in this repo to an
**EffectCraft WASM effect plugin** (ABI v1).

It implements the same Figma-style progressive blur: a variable blur that ramps
from sharp to soft along the line between two points.

## What works

- Same algorithm as the AE version: per-pixel radius from projection onto P1->P2,
  5 curve modes (Linear / Ease In / Ease Out / Ease In Out / Exponential), 3 box-blur
  passes per axis with an O(1) prefix-sum per line and fractional-radius interpolation.
- Premultiplied RGBA f32 processing (matches EffectCraft's pixel contract and avoids
  transparent-edge halos).
- `scale`-aware radii so preview resolution renders at the intended strength.
- Portable: runs on Linux, macOS, Windows (EffectCraft desktop/CLI) as a sandboxed WASM module.

## Controls (EffectCraft)

| Control | Meaning |
|---|---|
| Point 1 / Point 2 | Endpoints of the blur gradient (layer-relative points) |
| Point 1 / Point 2 Blur Radius | Blur radius at each point (px), 0-250 |
| Curve | Ramp shape |
| Swap Points / Swap Amounts | Convenience toggles |

## Install (EffectCraft)

Build the `.wasm` (or use the one you built):

```bash
cd effectcraft-progressive-blur
cargo build --release --target wasm32-unknown-unknown
```

Then install it (either way):

- **UI:** Effect > Install Effect Plug-in… and pick
  `target/wasm32-unknown-unknown/release/progressive_blur.wasm`
- **Manual:** copy the `.wasm` into `~/.config/effectcraft/Plug-ins/`
- **CLI:** `effectcraft-cli exec effect.plugins.load '{"path": "/abs/path/to/progressive_blur.wasm"}'`

After install it appears as **Effect > Blur & Sharpen > Progressive Blur** (and in
Effects & Presets). Parameters are keyframable like any EffectCraft effect.

## GPU / Linux note (important)

The original AE plugin has a **Metal GPU** path (macOS) and a CPU fallback. This
EffectCraft port is a **WASM CPU** effect.

Why: EffectCraft's WASM effect ABI runs modules in a sandbox with *no imports*
(no GPU, no threads, no filesystem) — see `docs/plugins.md` in the EffectCraft
repo. That makes plugins safe and portable, but it means a WASM plugin cannot
drive a GPU directly.

**How to get real GPU acceleration on Linux (same algorithm):** the blur is
already structured as a GPU-friendly per-line scan + box evaluation. The
reference GPU kernels are:

- `../FPB_Core.h` / `../FPB_Metal.h` — original Metal compute kernels (macOS)
- `gpu/progressive_blur.wgsl` — WGSL translation reference for a wgpu/Vulkan
  compute path (Linux/portable)

To run this on the Linux GPU inside EffectCraft, the effect needs to be
implemented as a **native/built-in Rust effect** in the EffectCraft engine (using
wgpu) or as a native Rust plugin (`EffectPlugin` trait, linked into the app),
not as a sandboxed WASM module. The WGSL/Metal kernels above map directly to
that integration (same `FPBParams`, same 3-pass H/V box blur).

## Limitations vs the AE version

- **No buffer expansion / spill past layer bounds.** The AE plugin grows the
  output buffer so the blur spills outside the layer edge. A WASM effect plugin
  processes the provided layer buffer in place and cannot expand it.
- **CPU, single-threaded** (WASM sandbox). Fine for typical layers; large 4K
  heavy-radius blurs will be slower than the AE Metal path.
- **Swap Points/Amounts** are checkboxes (toggle) rather than AE's one-shot
  action buttons.

## Source layout

- `src/lib.rs` — the WASM plugin (ABI 1: `ec_api_version/manifest/alloc/render`)
- `gpu/progressive_blur.wgsl` — WGSL compute reference for a Linux GPU path
- `Cargo.toml` — standalone cdylib crate (`wasm32-unknown-unknown`)
