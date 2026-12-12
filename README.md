# Rust'o'rama

GPU-accelerated 32-bit scene-linear panorama & HDRI stitching studio written in 100% safe Rust (`wgpu` + `eframe`/`egui`).

Built for VFX HDRIs (16K 32-bit EXR / Radiance HDR), ultra-high-resolution 360° backplates (up to 30K×15K 16-bit TIFF), and 32-bit scene-linear **Focus Stacking** directly from camera RAW/DNG/CR3 or bracketed exposures.

> **Watch the Full Feature Showreel (24 fps MP4):** [Rust'o'rama v0.5 Showreel — Panorama, 32-Bit HDRI, VFX 3D Lookdev & Focus Stacking Studio](https://github.com/Jarnold93/RustORamaGUI/releases/download/v0.5.1/rustorama_showreel.mp4)

![Rust'o'rama Studio GUI — 6×10MP Panorama Stitch with Cyan Min-Cut Seams & GPU Tonemapping](docs/images/studio_gui.png)

---

## Stitched Output Examples

| Gothic Cathedral Interior (3 frames · `2.98 px RMS`) |
|---|
| ![Cathedral Panorama](docs/images/example_cathedral.png) |

| Budapest 6-Panel Map (`2.73 px RMS`) | High-Detail Planar Text (`2.10 px RMS`) |
|---|---|
| ![Budapest 6-Panel Stitch](docs/images/example_budapest.png) | ![Newspaper 4-Panel Stitch](docs/images/example_newspaper.png) |

---

## Key Features

- **Full 32-Bit Scene-Linear HDR Pipeline:** Native RAW/DNG demosaicing (`rawler`), iPhone `.heic`/`.heif` decoding (`heic-native`, zero C++ deps), 2–N exposure-bracket HDR merging (or Mertens exposure fusion), Brown & Lowe photometric exposure/white-balance/vignetting compensation, and bright-source sun-disk pinning to prevent Laplacian ringing halos.
- **Pure-Rust Alignment & Calibration:** 5-octave DoG/RootSIFT feature extraction, multi-FOV 2-point Spherical RANSAC, MST pose graph initialization, two-stage Sparse Schur-Complement Levenberg-Marquardt Bundle Adjustment (`faer` + `nalgebra`) with Brown-Conrady radial distortion (`a, b, c`) and EXIF focal-length bounds, plus automatic tripod horizon leveling.
- **GPU Compute Tiled Renderer (`wgpu`):** Out-of-core tiled inverse spherical warping, Boykov-Kolmogorov ±180° wrap-around optimal seam finding, multi-band Laplacian pyramid HDR blending, runtime GPU capability probing, and VRAM-cached WGSL viewport tonemapping (`Linear` / `ACEScg` / `Rec.2020` → `sRGB` / `Display P3` / `Linear` / `ACES Filmic` / `Reinhard`).
- **Interactive Studio GUI (`rustorama-gui`):**
  - Adaptive viewport resolution (2K → 4K → 8K on zoom) + interactive **360° Look** spherical viewer
  - **Live HDR Pixel Inspector** (Linear RGB + EV stops) & GPU **False-Color EV / Clipping Zebra** overlays
  - **Guided Generative Fill** (5-level coarse-to-fine Pyramid PatchMatch + boundary illumination diffusion, 360° wrap-around, Red sample / Green fill brushes & marquees)
  - **60 FPS Clone Stamp Retouch** (partial GPU texture upload, 360° wrap-around) & **Interactive Manual Crop** — all persisted in `.rustorama` project files and automatically replayed onto 16K/30K exports
  - **Dedicated `Simple | VFX | Focus` 3-Way Workspace Toggle:**
    - **`Simple` Mode:** Clean, uncluttered panorama & HDRI stitching studio (`Ingest | Align | Blend | Render`).
    - **`VFX` Mode:** Unlocks the **`VFX` Tab** with an interactive **3D PBR Model Viewer** (load textured `.OBJ` / `.GLB` models, orbit & spin your 32-bit HDRI live, switch **Textured / 18% Matte Gray / Chrome Mirror**, and scrub **Roughness / Metalness**), **Macbeth 24-Patch ColorChecker 3×3 CCM Calibration**, **Live 3-Ball Lookdev Popout**, **Clipped Sun-Disk Reconstruction & Auto Sun Centering**, **Virtual Cinema Camera Backplate Extraction** (Full Frame / ARRI Alexa 35 / RED V-Raptor), **Compact 16-bit Half-Float EXR**, and **USD (`.usda`) / Blender (`.py`) DomeLight Rig Export**.
    - **`Focus` Mode (Focus Stacking Studio):** Dedicated Depth-of-Field workspace separate from panorama stitching, featuring sequential neighbor-chained **Focus-Breathing Alignment** with per-frame confidence telemetry, **4 Fusion Engines** (`Laplacian Pyramid`, `Hybrid`, `Weighted`, `Depth-Map Guided`), 3×3 spatial consistency & background noise floor filtering, color-coded **Focus Depth Map** (`Near Cyan → Mid Gold → Far Magenta`), CLI `stitch-cli focus-stack`, and 1-click PNG / 16-bit TIFF / 32-bit EXR export.

---

## Workspace Architecture

| Crate | Purpose |
|---|---|
| `crates/heic-native` | Zero-C++, `#![forbid(unsafe_code)]` native OS HEIC/HEIF decoder (WinRT `BitmapDecoder` on Windows, `ImageIO`/`sips` on macOS, `heif-convert`/`ffmpeg` on Linux) |
| `crates/stitch-core` | Sparse Schur-complement bundle adjustment, spherical RANSAC, DoG/RootSIFT, optimal seam solver, camera & post-edit models |
| `crates/stitch-gpu` | `wgpu` inverse warp shader, multi-band Laplacian tile-pyramid blender, GPU tonemapper & capability probe |
| `crates/stitch-io` | RAW/DNG decoding, EXIF parsing, HDR bracket merging, Focus Stacking (focus-breathing alignment + Laplacian pyramid fusion), photographic VST denoiser, EXR/HDR/TIFF16/PSD/PNG export |
| `crates/stitch-engine` | Session orchestration, alignment pipeline, 360° Pyramid PatchMatch, Nadir/Zenith pole patcher, tiled GPU render & post-edit replay |
| `crates/stitch-gui` | Desktop studio UI (`eframe`/`egui`), panic-protected async worker thread, floating pro tool windows |
| `crates/stitch-cli` | Headless CLI for automated stitching, batch processing, and project re-rendering |

---

## Quick Start

### Prerequisites
- Rust toolchain (Edition 2024 / `rustc 1.85+`)
- Vulkan, DirectX 12, or Metal compatible GPU

### Build & Run the Studio GUI
```bash
cargo run --release -p stitch-gui
```

### Run Headless CLI
```bash
cargo run --release -p stitch-cli -- stitch path/to/frames/*.dng \
  --projection equirectangular --width 16384 --height 8192 \
  --crop --exposure-comp --optimize-distortion \
  --out-exr panorama_16k.exr --out-png preview.png
```

### Run Tests
```bash
cargo test --workspace
```

---

## License

Licensed under the [MIT License](LICENSE).
