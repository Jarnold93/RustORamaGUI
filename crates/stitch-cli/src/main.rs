//! Carbon Panorama & 32-bit HDRI Stitching CLI.

use anyhow::{Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;
use std::time::Instant;

use stitch_core::model::OutputProjection;
use stitch_engine::webview::write_web_viewer_html;
use stitch_engine::{AlignOptions, RenderOptions, StitchSession};
use stitch_io::focus_stack::{FocusMergeMethod, FocusStackOptions, merge_focus_stack_with_options};
use stitch_io::{load_linear_image, write_exr_rgba32f, write_tonemapped_png};

#[derive(Clone, Copy, ValueEnum)]
enum FocusMethodArg {
    Pyramid,
    Hybrid,
    Weighted,
    Depthmap,
}

impl From<FocusMethodArg> for FocusMergeMethod {
    fn from(m: FocusMethodArg) -> Self {
        match m {
            FocusMethodArg::Pyramid => FocusMergeMethod::Pyramid,
            FocusMethodArg::Hybrid => FocusMergeMethod::Hybrid,
            FocusMethodArg::Weighted => FocusMergeMethod::Weighted,
            FocusMethodArg::Depthmap => FocusMergeMethod::DepthMap,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum ProjectionArg {
    Equirectangular,
    Cylindrical,
    Rectilinear,
    Mercator,
    Stereographic,
    LittlePlanet,
    Fisheye,
}

impl From<ProjectionArg> for OutputProjection {
    fn from(p: ProjectionArg) -> Self {
        match p {
            ProjectionArg::Equirectangular => OutputProjection::Equirectangular,
            ProjectionArg::Cylindrical => OutputProjection::Cylindrical,
            ProjectionArg::Rectilinear => OutputProjection::Rectilinear,
            ProjectionArg::Mercator => OutputProjection::Mercator,
            ProjectionArg::Stereographic => OutputProjection::Stereographic,
            ProjectionArg::LittlePlanet => OutputProjection::StereographicDown,
            ProjectionArg::Fisheye => OutputProjection::Fisheye,
        }
    }
}

#[derive(Parser)]
#[command(name = "stitch-cli", about = "Carbon GPU-accelerated panorama & 32-bit HDRI stitcher")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Focus-stack a sequence of focus-bracketed frames (RAW/DNG/CR3/JPEG/PNG/TIFF) into a single sharp image.
    FocusStack {
        /// Input focus-bracketed frames.
        #[arg(required = true)]
        images: Vec<PathBuf>,

        /// Fusion method: pyramid, hybrid, weighted, or depthmap.
        #[arg(long, value_enum, default_value_t = FocusMethodArg::Pyramid)]
        method: FocusMethodArg,

        /// Spatial consistency passes (0..=2).
        #[arg(long, default_value_t = 1)]
        consistency: u8,

        /// Background sharpness noise floor.
        #[arg(long, default_value_t = 0.002)]
        contrast_threshold: f32,

        /// Disable sequential focus-breathing alignment.
        #[arg(long, default_value_t = false)]
        no_align: bool,

        /// Output tone-mapped PNG path.
        #[arg(long, default_value = "focus_stack.png")]
        out_png: PathBuf,

        /// Optional 32-bit scene-linear EXR output path.
        #[arg(long)]
        out_exr: Option<PathBuf>,

        /// Optional exposure offset in EV for PNG output.
        #[arg(long, default_value_t = 0.0)]
        exposure: f32,
    },

    /// Automatically align, seam-find, GPU-warp, and multi-band blend a set of images.
    Stitch {
        /// Input image paths (JPEG, PNG, TIFF, EXR).
        #[arg(required = true)]
        images: Vec<PathBuf>,

        /// Number of exposure brackets per camera view (1 = single exposure, 3/5 = HDR merge).
        #[arg(long, default_value_t = 1)]
        brackets_per_view: usize,

        /// Output 32-bit scene-linear EXR path.
        #[arg(long, default_value = "panorama.exr")]
        out_exr: PathBuf,

        /// Optional ACES tone-mapped PNG preview path.
        #[arg(long)]
        out_png: Option<PathBuf>,

        /// Optional standalone interactive 360° HTML5 WebGL viewer path (requires --out-png).
        #[arg(long)]
        out_web: Option<PathBuf>,

        /// Output panorama projection.
        #[arg(long, value_enum, default_value_t = ProjectionArg::Equirectangular)]
        projection: ProjectionArg,

        /// Output horizontal FoV in degrees.
        #[arg(long, default_value_t = 360.0)]
        fov_h: f64,

        /// Output vertical FoV in degrees.
        #[arg(long, default_value_t = 180.0)]
        fov_v: f64,

        /// Output width in pixels.
        #[arg(long, default_value_t = 4096)]
        width: u32,

        /// Output height in pixels.
        #[arg(long, default_value_t = 2048)]
        height: u32,

        /// GPU output tile size in pixels.
        #[arg(long, default_value_t = 1024)]
        tile_size: u32,

        /// Number of multi-band Laplacian pyramid levels (2..=7).
        #[arg(long, default_value_t = 5)]
        pyramid_levels: usize,

        /// Exposure EV offset for the tone-mapped PNG preview.
        #[arg(long, default_value_t = 0.0)]
        exposure: f32,

        /// Auto-crop output to the tight valid pixel bounding box.
        #[arg(long, default_value_t = false)]
        crop: bool,

        /// Unlock radial distortion (a, b, c) in Stage-2 bundle adjustment.
        #[arg(long, default_value_t = true)]
        optimize_distortion: bool,

        /// Enable Brown & Lowe photometric exposure gain compensation.
        #[arg(long, default_value_t = true)]
        exposure_comp: bool,

        /// Optional path to export a layered Photoshop (.psd) file.
        #[arg(long)]
        out_psd: Option<PathBuf>,

        /// Optional path to save the solved StitchProject (.rustorama or .json).
        #[arg(long)]
        save_project: Option<PathBuf>,

        /// Enable per-channel RGB white balance compensation.
        #[arg(long, default_value_t = false)]
        wb_comp: bool,

        /// Enable radial vignetting estimation & correction.
        #[arg(long, default_value_t = false)]
        vignetting: bool,

        /// Use Mertens Exposure Fusion instead of 32-bit HDR merge when brackets_per_view > 1.
        #[arg(long, default_value_t = false)]
        fusion: bool,

        /// Override initial focal length in pixels (skips EXIF estimate).
        #[arg(long)]
        focal_px: Option<f64>,
    },

    /// Batch-stitch every subfolder of images inside a root directory.
    Batch {
        /// Root directory containing one subfolder per panorama.
        root_dir: PathBuf,
        #[arg(long, default_value_t = 4096)]
        width: u32,
        #[arg(long, default_value_t = 2048)]
        height: u32,
        #[arg(long, default_value_t = 1)]
        brackets_per_view: usize,
    },

    /// Re-render a previously saved StitchProject (.json or .toml) headlessly.
    RenderProject {
        /// Path to saved StitchProject JSON/TOML.
        project: PathBuf,
        #[arg(long, default_value = "panorama.exr")]
        out_exr: PathBuf,
        #[arg(long)]
        out_png: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = ProjectionArg::Equirectangular)]
        projection: ProjectionArg,
        #[arg(long, default_value_t = 360.0)]
        fov_h: f64,
        #[arg(long, default_value_t = 180.0)]
        fov_v: f64,
        #[arg(long, default_value_t = 4096)]
        width: u32,
        #[arg(long, default_value_t = 2048)]
        height: u32,
        #[arg(long, default_value_t = 1024)]
        tile_size: u32,
        #[arg(long, default_value_t = 5)]
        pyramid_levels: usize,
        #[arg(long, default_value_t = false)]
        crop: bool,
        #[arg(long, default_value_t = 0.0)]
        exposure: f32,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let t0 = Instant::now();

    match cli.command {
        Commands::Stitch {
            images,
            brackets_per_view,
            out_exr,
            out_png,
            out_web,
            projection,
            fov_h,
            fov_v,
            width,
            height,
            tile_size,
            pyramid_levels,
            exposure,
            crop,
            optimize_distortion,
            exposure_comp,
            out_psd,
            save_project,
            wb_comp,
            vignetting,
            fusion,
            focal_px,
        } => {
            ensure!(images.len() >= 2, "Need at least 2 images");
            let bmode = if fusion {
                stitch_engine::BracketMode::ExposureFusion
            } else {
                stitch_engine::BracketMode::HdrLinear
            };
            let mut session = StitchSession::from_images_with_mode(
                &images,
                brackets_per_view,
                bmode,
                focal_px,
                |_, msg| {
                    println!("  {msg}");
                },
            )?;
            println!(
                "GPU Adapter: {} ({:?})",
                session.gpu.adapter_info.name, session.gpu.adapter_info.backend
            );

            let summary = session.align_and_optimize(
                &AlignOptions {
                    optimize_distortion,
                    ..Default::default()
                },
                |_, msg| println!("  {msg}"),
            )?;
            println!(
                "Aligned {}/{} views | {} pairs | {} inliers | RMS: {:.3} px -> {:.3} px | f={:.1} px",
                summary.connected_views,
                session.assets.len(),
                summary.verified_pairs,
                summary.inlier_control_points,
                summary.stage1_rms_px,
                summary.final_rms_px,
                summary.solved_focal_px
            );

            let evs = session.solve_photometry_and_seams(
                exposure_comp,
                wb_comp,
                vignetting,
                16.0,
                |_, msg| {
                    println!("  {msg}");
                },
            )?;
            println!(
                "Exposure trims (EV): {:?}",
                evs.iter().map(|e| (e * 1000.0).round() / 1000.0).collect::<Vec<_>>()
            );

            if let Some(proj_path) = save_project {
                let json = serde_json::to_string_pretty(&session.project)?;
                std::fs::write(&proj_path, json)?;
                println!("Saved project to {}", proj_path.display());
            }

            let out_proj: OutputProjection = projection.into();
            let render_opts = RenderOptions {
                width,
                height,
                projection: out_proj,
                fov_deg: [fov_h, fov_v],
                tile_size,
                pyramid_levels,
                bright_source_start: 16.0,
                bright_source_full: 64.0,
                crop_valid: crop,
                crop_fill_mode: if crop {
                    stitch_engine::CropFillMode::AutoCrop
                } else {
                    stitch_engine::CropFillMode::FullCanvas
                },
            };
            let rendered = session.render_tiled_linear(&render_opts, |_, _| {})?;

            println!("Exporting {}x{} 32-bit EXR to {}...", rendered.width, rendered.height, out_exr.display());
            write_exr_rgba32f(&out_exr, &rendered)?;

            if let Some(ref psd_path) = out_psd {
                println!("Exporting layered Photoshop PSD to {}...", psd_path.display());
                session.export_layered_psd(&rendered, &render_opts, psd_path, exposure, |_, _| {})?;
            }

            if let Some(ref png_path) = out_png {
                println!("Exporting ACES PNG preview to {}...", png_path.display());
                write_tonemapped_png(png_path, &rendered, exposure)?;
                if let Some(web_path) = out_web {
                    let img_name = png_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("panorama.png");
                    write_web_viewer_html(&web_path, img_name, "RustORamaGUI Panorama")?;
                    println!("Exported 360° interactive web viewer to {}", web_path.display());
                }
            }

            println!("Done in {:.2}s!", t0.elapsed().as_secs_f64());
        }

        Commands::Batch {
            root_dir,
            width,
            height,
            brackets_per_view,
        } => {
            for entry in std::fs::read_dir(&root_dir)? {
                let entry = entry?;
                if !entry.file_type()?.is_dir() {
                    continue;
                }
                let dir = entry.path();
                let mut imgs: Vec<PathBuf> = std::fs::read_dir(&dir)?
                    .filter_map(|e| e.ok().map(|x| x.path()))
                    .filter(|p| {
                        p.extension()
                            .and_then(|s| s.to_str())
                            .is_some_and(|ext| {
                                matches!(
                                    ext.to_ascii_lowercase().as_str(),
                                    "jpg" | "jpeg" | "png" | "tif" | "tiff" | "exr" | "hdr"
                                        | "dng" | "arw" | "cr2" | "cr3" | "nef" | "raf"
                                        | "orf" | "rw2" | "pef" | "srw"
                                )
                            })
                    })
                    .collect();
                imgs.sort();
                if imgs.len() < 2 {
                    continue;
                }
                println!("=== Batch stitching {} ({} files) ===", dir.display(), imgs.len());
                let mut s = StitchSession::from_images(&imgs, brackets_per_view, None, |_, _| {})?;
                s.align_and_optimize(&AlignOptions::default(), |_, _| {})?;
                s.solve_exposure_and_seams(true, 16.0, |_, _| {})?;
                let rendered = s.render_tiled_linear(
                    &RenderOptions {
                        width,
                        height,
                        ..Default::default()
                    },
                    |_, _| {},
                )?;
                let exr_out = dir.join("panorama.exr");
                let png_out = dir.join("panorama.png");
                write_exr_rgba32f(&exr_out, &rendered)?;
                write_tonemapped_png(&png_out, &rendered, 0.0)?;
                println!("  Wrote {} & {}", exr_out.display(), png_out.display());
            }
            println!("Batch complete in {:.2}s!", t0.elapsed().as_secs_f64());
        }

        Commands::FocusStack {
            images,
            method,
            consistency,
            contrast_threshold,
            no_align,
            out_png,
            out_exr,
            exposure,
        } => {
            ensure!(images.len() >= 2, "FocusStack requires at least 2 input images");
            println!("Loading {} focus-bracketed frames...", images.len());
            let mut frames = Vec::with_capacity(images.len());
            for p in &images {
                frames.push(load_linear_image(p)?);
            }
            let opts = FocusStackOptions {
                method: method.into(),
                align_focus_breathing: !no_align,
                consistency: consistency.min(2),
                contrast_threshold,
            };
            let res = merge_focus_stack_with_options(&frames, &opts, |_, msg| {
                println!("  {msg}");
            })?;
            let min_conf = res.confidences.iter().copied().fold(1.0_f32, f32::min);
            let max_breath = res
                .alignments
                .iter()
                .map(|(s, _, _)| (s - 1.0).abs() * 100.0)
                .fold(0.0_f32, f32::max);
            println!(
                "Aligned {} frames ({}x{}) | max breathing: {:.2}% | min confidence: {:.1}%",
                frames.len(),
                res.image.width,
                res.image.height,
                max_breath,
                min_conf * 100.0
            );
            write_tonemapped_png(&out_png, &res.image, exposure)?;
            if let Some(exr_path) = out_exr {
                write_exr_rgba32f(&exr_path, &res.image)?;
            }
            println!(
                "Focus stack saved to {} in {:.2}s!",
                out_png.display(),
                t0.elapsed().as_secs_f64()
            );
        }

        Commands::RenderProject {
            project,
            out_exr,
            out_png,
            projection,
            fov_h,
            fov_v,
            width,
            height,
            tile_size,
            pyramid_levels,
            crop,
            exposure,
        } => {
            let mut session = StitchSession::from_project_file(&project, |_, msg| {
                println!("  {msg}");
            })?;
            session.solve_exposure_and_seams(true, 16.0, |_, msg| println!("  {msg}"))?;
            let rendered = session.render_tiled_linear(
                &RenderOptions {
                    width,
                    height,
                    projection: projection.into(),
                    fov_deg: [fov_h, fov_v],
                    tile_size,
                    pyramid_levels,
                    bright_source_start: 16.0,
                    bright_source_full: 64.0,
                    crop_valid: crop,
                    crop_fill_mode: if crop {
                        stitch_engine::CropFillMode::AutoCrop
                    } else {
                        stitch_engine::CropFillMode::FullCanvas
                    },
                },
                |_, _| {},
            )?;
            write_exr_rgba32f(&out_exr, &rendered)?;
            if let Some(png_path) = out_png {
                write_tonemapped_png(&png_path, &rendered, exposure)?;
            }
            println!("Rendered project in {:.2}s!", t0.elapsed().as_secs_f64());
        }
    }

    Ok(())
}
