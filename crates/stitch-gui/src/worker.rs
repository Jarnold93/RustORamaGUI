//! Background GPU worker thread for non-blocking image loading, alignment, preview & EXR export.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use eframe::egui;
use stitch_core::model::{ControlPoint, ControlPointKind, LensProjection, OutputProjection, PostEditStack};
use stitch_engine::webview::write_web_viewer_html;
use stitch_engine::{
    AlignOptions, AlignSummary, BracketMode, CropFillMode, RenderOptions, StitchSession,
};
use stitch_io::{
    LinearImage, write_exr_rgba32f, write_linear_tiff16, write_radiance_hdr, write_tonemapped_png,
    write_tonemapped_tiff16,
};

#[derive(Debug, Clone)]
pub struct FrameCardInfo {
    pub label: String,
    pub dims: [u32; 2],
    pub focal_mm: Option<f64>,
    pub ev_offset: f64,
    pub ypr_deg: [f64; 3],
    pub enabled: bool,
    pub aligned: bool,
    pub bracket_count: usize,
    pub thumb_dims: (u32, u32),
    pub thumb_rgba8: Vec<u8>,
}

pub enum WorkerCmd {
    LoadImages {
        paths: Vec<PathBuf>,
        brackets_per_view: usize,
        bracket_mode: BracketMode,
        focal_override: Option<f64>,
        lens_projection: LensProjection,
        auto_align: bool,
        preview_proj: OutputProjection,
        preview_fov: [f64; 2],
        crop_fill_mode: CropFillMode,
        exposure_comp: bool,
        pyramid_levels: usize,
        bright_start: f32,
    },
    SetViewEnabled {
        view_idx: usize,
        enabled: bool,
        preview_proj: OutputProjection,
        preview_fov: [f64; 2],
        crop_fill_mode: CropFillMode,
        exposure_comp: bool,
        pyramid_levels: usize,
        bright_start: f32,
    },
    SetLensProjection {
        lens_projection: LensProjection,
    },
    ApplyLensAndRealign {
        lens_projection: LensProjection,
        focal_override: Option<f64>,
        opts: AlignOptions,
        exposure_comp: bool,
        preview_proj: OutputProjection,
        preview_fov: [f64; 2],
        crop_fill_mode: CropFillMode,
        pyramid_levels: usize,
        bright_start: f32,
    },
    UpdateViewPoseAndPreview {
        view_idx: usize,
        ypr_deg: [f64; 3],
        exposure_comp: bool,
        preview_proj: OutputProjection,
        preview_fov: [f64; 2],
        crop_fill_mode: CropFillMode,
        pyramid_levels: usize,
        bright_start: f32,
    },
    LoadProject {
        path: PathBuf,
        crop_fill_mode: CropFillMode,
        exposure_comp: bool,
        pyramid_levels: usize,
        bright_start: f32,
    },
    AlignAndPreview {
        opts: AlignOptions,
        exposure_comp: bool,
        preview_proj: OutputProjection,
        preview_fov: [f64; 2],
        crop_fill_mode: CropFillMode,
        pyramid_levels: usize,
        bright_start: f32,
    },
    UpdateLensAndPreview {
        radial_abc: [f64; 3],
        exposure_comp: bool,
        preview_proj: OutputProjection,
        preview_fov: [f64; 2],
        crop_fill_mode: CropFillMode,
        pyramid_levels: usize,
        bright_start: f32,
    },
    RenderPreview {
        projection: OutputProjection,
        fov_deg: [f64; 2],
        crop_fill_mode: CropFillMode,
        pyramid_levels: usize,
        bright_start: f32,
        recompute_seams: bool,
        exposure_comp: bool,
        wb_comp: bool,
        vignetting_comp: bool,
        preview_width: u32,
        fast_progressive: bool,
    },
    SaveProject {
        path: PathBuf,
    },
    LevelHorizonAndPreview {
        projection: OutputProjection,
        fov_deg: [f64; 2],
        crop_fill_mode: CropFillMode,
        pyramid_levels: usize,
        bright_start: f32,
        exposure_comp: bool,
    },
    LoadFullResFrame {
        view_idx: usize,
    },
    DenoiseSourceFrames {
        only_view: Option<usize>,
        luma_strength: f32,
        chroma_strength: f32,
        projection: OutputProjection,
        fov_deg: [f64; 2],
        crop_fill_mode: CropFillMode,
        pyramid_levels: usize,
        bright_start: f32,
        exposure_comp: bool,
    },
    ApplyGuidedGenFill {
        image: LinearImage,
        sample_mask: Vec<u8>,
        fill_mask: Vec<u8>,
        wrap_x: bool,
    },
    SyncPostEdits {
        edits: PostEditStack,
    },
    RotateAllViewsYpr {
        dyaw_deg: f64,
        dpitch_deg: f64,
        droll_deg: f64,
        projection: OutputProjection,
        fov_deg: [f64; 2],
        crop_fill_mode: CropFillMode,
        pyramid_levels: usize,
        bright_start: f32,
        exposure_comp: bool,
    },
    LoadControlPointPair {
        view_a: usize,
        view_b: usize,
    },
    AddManualControlPoints {
        points: Vec<(usize, usize, [f64; 2], [f64; 2])>,
        opts: AlignOptions,
        exposure_comp: bool,
        preview_proj: OutputProjection,
        preview_fov: [f64; 2],
        crop_fill_mode: CropFillMode,
        pyramid_levels: usize,
        bright_start: f32,
    },
    RunBatchQueue {
        folders: Vec<PathBuf>,
        brackets_per_view: usize,
        bracket_mode: BracketMode,
        lens_projection: LensProjection,
        render_opts: RenderOptions,
        export_exr: bool,
        export_tiff16: bool,
        export_png: bool,
        output_srgb: bool,
        exposure_ev: f32,
    },
    RunFocusStack {
        opts: stitch_io::focus_stack::FocusStackOptions,
    },
    ExportFocusStack {
        image: LinearImage,
        path: PathBuf,
        exposure_ev: f32,
        is_exr: bool,
        is_tiff16: bool,
    },
    ExportFull {
        render_opts: RenderOptions,
        post_edits: PostEditStack,
        out_exr: Option<PathBuf>,
        out_hdr: Option<PathBuf>,
        out_tiff16: Option<PathBuf>,
        out_psd: Option<PathBuf>,
        out_png: Option<PathBuf>,
        out_web: Option<PathBuf>,
        exposure_ev: f32,
        output_srgb: bool,
    },
}

pub enum WorkerEvent {
    Progress {
        fraction: f32,
        message: String,
    },
    GpuInfo {
        adapter_name: String,
        backend: String,
    },
    FramesLoaded {
        cards: Vec<FrameCardInfo>,
        focal_px: f64,
        radial_abc: [f64; 3],
    },
    Aligned {
        summary: AlignSummary,
        cards: Vec<FrameCardInfo>,
    },
    PreviewReady {
        linear: LinearImage,
        effective_fov_deg: [f64; 2],
        seam_overlay_mask: Vec<u8>, // 1 byte per preview pixel: 1 = dashed cyan seam
        label_grid: Vec<u16>,       // winning view index per preview pixel (for filmstrip highlight)
        cards: Vec<FrameCardInfo>,
    },
    FullResFrameReady {
        #[allow(dead_code)]
        view_idx: usize,
        label: String,
        linear: LinearImage,
    },
    GuidedGenFillReady {
        linear: LinearImage,
    },
    ControlPointPairReady {
        view_a: usize,
        view_b: usize,
        label_a: String,
        label_b: String,
        img_a: LinearImage,
        img_b: LinearImage,
    },
    PostEditsLoaded {
        edits: PostEditStack,
    },
    FocusStackReady {
        linear: LinearImage,
        depth_map: Vec<u8>,
        alignments: Vec<(f32, f32, f32)>,
        confidences: Vec<f32>,
        frame_count: usize,
    },
    ExportComplete {
        message: String,
    },
    Error(String),
}

pub struct WorkerHandle {
    pub tx: Sender<WorkerCmd>,
    pub rx: Receiver<WorkerEvent>,
    pub cancel_flag: Arc<AtomicBool>,
}

impl WorkerHandle {
    pub fn spawn(ctx: egui::Context) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (evt_tx, evt_rx) = mpsc::channel::<WorkerEvent>();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let worker_cancel = Arc::clone(&cancel_flag);

        thread::spawn(move || {
            let mut session: Option<StitchSession> = None;
            let mut current_preview_width: u32 = 2048;

            let send = |evt: WorkerEvent| {
                let _ = evt_tx.send(evt);
                ctx.request_repaint();
            };

            // Panic-watchdog outer loop: if any command panics unexpectedly, recover cleanly,
            // report the error to the UI (clearing `busy`), and keep processing future commands.
            loop {
                let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    while let Ok(cmd) = cmd_rx.recv() {
                        worker_cancel.store(false, Ordering::Relaxed);
                match cmd {
                    WorkerCmd::LoadImages {
                        paths,
                        brackets_per_view,
                        bracket_mode,
                        focal_override,
                        lens_projection,
                        auto_align,
                        preview_proj,
                        preview_fov,
                        crop_fill_mode,
                        exposure_comp,
                        pyramid_levels,
                        bright_start,
                    } => {
                        match StitchSession::from_images_with_mode(
                            &paths,
                            brackets_per_view,
                            bracket_mode,
                            focal_override,
                            |f, m| {
                                send(WorkerEvent::Progress {
                                    fraction: f * if auto_align { 0.25 } else { 1.0 },
                                    message: m.to_string(),
                                });
                            },
                        ) {
                            Ok(mut s) => {
                                for lens in s.project.lenses.values_mut() {
                                    lens.projection = lens_projection;
                                }
                                send(WorkerEvent::GpuInfo {
                                    adapter_name: s.gpu.adapter_info.name.clone(),
                                    backend: format!("{:?}", s.gpu.adapter_info.backend),
                                });
                                let primary = s.project.lenses.values().next().unwrap();
                                send(WorkerEvent::FramesLoaded {
                                    cards: build_cards(&s, false),
                                    focal_px: primary.focal_px,
                                    radial_abc: primary.radial_abc,
                                });

                                if auto_align && s.assets.len() >= 2 {
                                    match s.align_and_optimize_cancellable(
                                        &AlignOptions::default(),
                                        Some(&worker_cancel),
                                        |f, m| {
                                        send(WorkerEvent::Progress {
                                            fraction: 0.25 + f * 0.40,
                                            message: m.to_string(),
                                        });
                                    }) {
                                        Ok(summary) => {
                                            send(WorkerEvent::Aligned {
                                                summary,
                                                cards: build_cards(&s, true),
                                            });
                                            if let Err(e) = render_and_emit_preview(
                                                &mut s,
                                                preview_proj,
                                                preview_fov,
                                                crop_fill_mode,
                                                pyramid_levels,
                                                bright_start,
                                                true,
                                                exposure_comp,
                                                current_preview_width,
                                                0.65,
                                                &send,
                                            ) {
                                                send(WorkerEvent::Error(format!("{e:#}")));
                                            }
                                        }
                                        Err(e) => send(WorkerEvent::Error(format!("{e:#}"))),
                                    }
                                }
                                session = Some(s);
                            }
                            Err(e) => send(WorkerEvent::Error(format!("{e:#}"))),
                        }
                    }

                    WorkerCmd::SetViewEnabled {
                        view_idx,
                        enabled,
                        preview_proj,
                        preview_fov,
                        crop_fill_mode,
                        exposure_comp,
                        pyramid_levels,
                        bright_start,
                    } => {
                        let Some(ref mut s) = session else { continue };
                        if let Some(v) = s.project.views.get_mut(view_idx) {
                            v.enabled = enabled;
                        }
                        if let Err(e) = render_and_emit_preview(
                            s,
                            preview_proj,
                            preview_fov,
                            crop_fill_mode,
                            pyramid_levels,
                            bright_start,
                            true,
                            exposure_comp,
                            current_preview_width,
                            0.0,
                            &send,
                        ) {
                            send(WorkerEvent::Error(format!("{e:#}")));
                        }
                    }

                    WorkerCmd::SetLensProjection { lens_projection } => {
                        if let Some(ref mut s) = session {
                            for lens in s.project.lenses.values_mut() {
                                lens.projection = lens_projection;
                            }
                        }
                    }

                    WorkerCmd::ApplyLensAndRealign {
                        lens_projection,
                        focal_override,
                        opts,
                        exposure_comp,
                        preview_proj,
                        preview_fov,
                        crop_fill_mode,
                        pyramid_levels,
                        bright_start,
                    } => {
                        let Some(ref mut s) = session else {
                            send(WorkerEvent::Error("Load images first.".into()));
                            continue;
                        };
                        for lens in s.project.lenses.values_mut() {
                            lens.projection = lens_projection;
                            if let Some(f) = focal_override {
                                lens.focal_px = f;
                            }
                            lens.radial_abc = [0.0; 3];
                        }
                        match s.align_and_optimize_cancellable(
                            &opts,
                            Some(&worker_cancel),
                            |f, m| {
                            send(WorkerEvent::Progress {
                                fraction: f * 0.6,
                                message: m.to_string(),
                            });
                        }) {
                            Ok(summary) => {
                                send(WorkerEvent::Aligned {
                                    summary,
                                    cards: build_cards(s, true),
                                });
                                if let Err(e) = render_and_emit_preview(
                                    s,
                                    preview_proj,
                                    preview_fov,
                                    crop_fill_mode,
                                    pyramid_levels,
                                    bright_start,
                                    true,
                                    exposure_comp,
                                    current_preview_width,
                                    0.6,
                                    &send,
                                ) {
                                    send(WorkerEvent::Error(format!("{e:#}")));
                                }
                            }
                            Err(e) => send(WorkerEvent::Error(format!("{e:#}"))),
                        }
                    }

                    WorkerCmd::UpdateViewPoseAndPreview {
                        view_idx,
                        ypr_deg,
                        exposure_comp,
                        preview_proj,
                        preview_fov,
                        crop_fill_mode,
                        pyramid_levels,
                        bright_start,
                    } => {
                        let Some(ref mut s) = session else { continue };
                        if let Some(v) = s.project.views.get_mut(view_idx) {
                            v.pose.cam_to_world = stitch_core::model::ypr_degrees_to_quaternion(
                                ypr_deg[0], ypr_deg[1], ypr_deg[2],
                            );
                        }
                        if let Err(e) = render_and_emit_preview(
                            s,
                            preview_proj,
                            preview_fov,
                            crop_fill_mode,
                            pyramid_levels,
                            bright_start,
                            true,
                            exposure_comp,
                            current_preview_width,
                            0.0,
                            &send,
                        ) {
                            send(WorkerEvent::Error(format!("{e:#}")));
                        }
                    }

                    WorkerCmd::LoadProject {
                        path,
                        crop_fill_mode,
                        exposure_comp,
                        pyramid_levels,
                        bright_start,
                    } => match StitchSession::from_project_file(&path, |f, m| {
                        send(WorkerEvent::Progress {
                            fraction: f * 0.5,
                            message: m.to_string(),
                        });
                    }) {
                        Ok(mut s) => {
                            send(WorkerEvent::GpuInfo {
                                adapter_name: s.gpu.adapter_info.name.clone(),
                                backend: format!("{:?}", s.gpu.adapter_info.backend),
                            });
                            let primary = s.project.lenses.values().next().unwrap();
                            let proj = s.project.output.projection;
                            let fov = s.project.output.fov_deg;
                            send(WorkerEvent::FramesLoaded {
                                cards: build_cards(&s, true),
                                focal_px: primary.focal_px,
                                radial_abc: primary.radial_abc,
                            });
                            send(WorkerEvent::PostEditsLoaded {
                                edits: s.project.post_edits.clone(),
                            });
                            if let Err(e) = render_and_emit_preview(
                                &mut s,
                                proj,
                                fov,
                                crop_fill_mode,
                                pyramid_levels,
                                bright_start,
                                true,
                                exposure_comp,
                                current_preview_width,
                                0.5,
                                &send,
                            ) {
                                send(WorkerEvent::Error(format!("{e:#}")));
                            }
                            session = Some(s);
                        }
                        Err(e) => send(WorkerEvent::Error(format!("{e:#}"))),
                    },

                    WorkerCmd::AlignAndPreview {
                        opts,
                        exposure_comp,
                        preview_proj,
                        preview_fov,
                        crop_fill_mode,
                        pyramid_levels,
                        bright_start,
                    } => {
                        let Some(ref mut s) = session else {
                            send(WorkerEvent::Error("Load images first.".into()));
                            continue;
                        };
                        match s.align_and_optimize_cancellable(
                            &opts,
                            Some(&worker_cancel),
                            |f, m| {
                            send(WorkerEvent::Progress {
                                fraction: f * 0.6,
                                message: m.to_string(),
                            });
                        }) {
                            Ok(summary) => {
                                send(WorkerEvent::Aligned {
                                    summary,
                                    cards: build_cards(s, true),
                                });
                                if let Err(e) = render_and_emit_preview(
                                    s,
                                    preview_proj,
                                    preview_fov,
                                    crop_fill_mode,
                                    pyramid_levels,
                                    bright_start,
                                    true,
                                    exposure_comp,
                                    current_preview_width,
                                    0.6,
                                    &send,
                                ) {
                                    send(WorkerEvent::Error(format!("{e:#}")));
                                }
                            }
                            Err(e) => send(WorkerEvent::Error(format!("{e:#}"))),
                        }
                    }

                    WorkerCmd::UpdateLensAndPreview {
                        radial_abc,
                        exposure_comp,
                        preview_proj,
                        preview_fov,
                        crop_fill_mode,
                        pyramid_levels,
                        bright_start,
                    } => {
                        let Some(ref mut s) = session else { continue };
                        if let Some(lens) = s.project.lenses.values_mut().next() {
                            lens.radial_abc = radial_abc;
                        }
                        if let Err(e) = render_and_emit_preview(
                            s,
                            preview_proj,
                            preview_fov,
                            crop_fill_mode,
                            pyramid_levels,
                            bright_start,
                            true,
                            exposure_comp,
                            current_preview_width,
                            0.0,
                            &send,
                        ) {
                            send(WorkerEvent::Error(format!("{e:#}")));
                        }
                    }

                    WorkerCmd::RenderPreview {
                        projection,
                        fov_deg,
                        crop_fill_mode,
                        pyramid_levels,
                        bright_start,
                        recompute_seams,
                        exposure_comp,
                        wb_comp,
                        vignetting_comp,
                        preview_width,
                        fast_progressive,
                    } => {
                        current_preview_width = preview_width.clamp(1024, 8192);
                        let Some(ref mut s) = session else { continue };
                        if (recompute_seams || s.seam_labels.is_empty())
                            && let Err(e) = s.solve_photometry_and_seams(
                                exposure_comp,
                                wb_comp,
                                vignetting_comp,
                                bright_start,
                                |f, m| {
                                    send(WorkerEvent::Progress {
                                        fraction: f * 0.45,
                                        message: m.to_string(),
                                    });
                                },
                            )
                        {
                            send(WorkerEvent::Error(format!("{e:#}")));
                            continue;
                        }
                        // Progressive preview: emit a rapid 1024px pass first when requested so
                        // WB/Vignetting toggles give near-instant visual feedback!
                        if fast_progressive && current_preview_width > 1280 {
                            let _ = render_and_emit_preview(
                                s,
                                projection,
                                fov_deg,
                                crop_fill_mode,
                                pyramid_levels.min(4),
                                bright_start,
                                false,
                                exposure_comp,
                                1024,
                                0.45,
                                &send,
                            );
                        }
                        if let Err(e) = render_and_emit_preview(
                            s,
                            projection,
                            fov_deg,
                            crop_fill_mode,
                            pyramid_levels,
                            bright_start,
                            false,
                            exposure_comp,
                            current_preview_width,
                            0.65,
                            &send,
                        ) {
                            send(WorkerEvent::Error(format!("{e:#}")));
                        }
                    }

                    WorkerCmd::SaveProject { path } => {
                        let Some(ref s) = session else { continue };
                        let res = serde_json::to_string_pretty(&s.project)
                            .map_err(anyhow::Error::from)
                            .and_then(|j| std::fs::write(&path, j).map_err(anyhow::Error::from));
                        match res {
                            Ok(()) => send(WorkerEvent::ExportComplete {
                                message: format!("Saved project to {}", path.display()),
                            }),
                            Err(e) => send(WorkerEvent::Error(format!("Save failed: {e:#}"))),
                        }
                    }

                    WorkerCmd::LevelHorizonAndPreview {
                        projection,
                        fov_deg,
                        crop_fill_mode,
                        pyramid_levels,
                        bright_start,
                        exposure_comp,
                    } => {
                        let Some(ref mut s) = session else { continue };
                        s.level_horizon();
                        if let Err(e) = render_and_emit_preview(
                            s,
                            projection,
                            fov_deg,
                            crop_fill_mode,
                            pyramid_levels,
                            bright_start,
                            true,
                            exposure_comp,
                            current_preview_width,
                            0.0,
                            &send,
                        ) {
                            send(WorkerEvent::Error(format!("{e:#}")));
                        }
                    }

                    WorkerCmd::LoadFullResFrame { view_idx } => {
                        let Some(ref s) = session else { continue };
                        if let Some(asset) = s.assets.get(view_idx) {
                            send(WorkerEvent::FullResFrameReady {
                                view_idx,
                                label: asset.label.clone(),
                                linear: asset.image.clone(),
                            });
                        }
                    }

                    WorkerCmd::DenoiseSourceFrames {
                        only_view,
                        luma_strength,
                        chroma_strength,
                        projection,
                        fov_deg,
                        crop_fill_mode,
                        pyramid_levels,
                        bright_start,
                        exposure_comp,
                    } => {
                        let Some(ref mut s) = session else { continue };
                        let indices: Vec<usize> = match only_view {
                            Some(idx) if idx < s.assets.len() => vec![idx],
                            _ => (0..s.assets.len()).collect(),
                        };
                        let total = indices.len().max(1);
                        let mut total_delta = 0.0_f32;
                        let mut done_count = 0usize;

                        for (k, &vi) in indices.iter().enumerate() {
                            if worker_cancel.load(Ordering::Relaxed) {
                                break;
                            }
                            let label = s.assets[vi].label.clone();
                            send(WorkerEvent::Progress {
                                fraction: 0.05 + 0.75 * (k as f32 / total as f32),
                                message: format!(
                                    "RAW sensor denoising {label} ({}/{total})...",
                                    k + 1
                                ),
                            });
                            let delta = stitch_io::denoise::denoise_photographic_linear_split(
                                &mut s.assets[vi].image,
                                luma_strength,
                                chroma_strength,
                                Some(&worker_cancel),
                            );
                            if worker_cancel.load(Ordering::Relaxed) {
                                break;
                            }
                            total_delta += delta;
                            done_count += 1;

                            let (tw, th, thumb) =
                                s.assets[vi].image.to_thumbnail_rgba8(240, 150);
                            s.assets[vi].thumb_dims = (tw, th);
                            s.assets[vi].thumb_rgba8 = thumb;
                        }

                        if worker_cancel.load(Ordering::Relaxed) {
                            send(WorkerEvent::ExportComplete {
                                message: format!("RAW denoising cancelled after {done_count}/{total} frame(s)."),
                            });
                            continue;
                        }

                        let avg_delta = total_delta / done_count.max(1) as f32;
                        if let Some(vi) = only_view
                            && let Some(asset) = s.assets.get(vi)
                        {
                            send(WorkerEvent::FullResFrameReady {
                                view_idx: vi,
                                label: asset.label.clone(),
                                linear: asset.image.clone(),
                            });
                        }
                        if let Err(e) = render_and_emit_preview(
                            s,
                            projection,
                            fov_deg,
                            crop_fill_mode,
                            pyramid_levels,
                            bright_start,
                            false,
                            exposure_comp,
                            current_preview_width,
                            0.82,
                            &send,
                        ) {
                            send(WorkerEvent::Error(format!("{e:#}")));
                        } else {
                            send(WorkerEvent::ExportComplete {
                                message: format!(
                                    "Denoised {done_count} frame(s) via RAW Sensor Denoise (RMS Δ={avg_delta:.4})."
                                ),
                            });
                        }
                    }

                    WorkerCmd::ApplyGuidedGenFill {
                        mut image,
                        sample_mask,
                        fill_mask,
                        wrap_x,
                    } => {
                        stitch_engine::apply_guided_gen_fill_ex(
                            &mut image,
                            &sample_mask,
                            &fill_mask,
                            wrap_x,
                            Some(&worker_cancel),
                            |f, m| {
                                send(WorkerEvent::Progress {
                                    fraction: f,
                                    message: m.to_string(),
                                });
                            },
                        );
                        if worker_cancel.load(Ordering::Relaxed) {
                            send(WorkerEvent::ExportComplete {
                                message: "Guided Gen Fill cancelled.".into(),
                            });
                        } else {
                            send(WorkerEvent::GuidedGenFillReady { linear: image });
                        }
                    }

                    WorkerCmd::SyncPostEdits { edits } => {
                        if let Some(ref mut s) = session {
                            s.project.post_edits = edits;
                        }
                    }

                    WorkerCmd::RotateAllViewsYpr {
                        dyaw_deg,
                        dpitch_deg,
                        droll_deg,
                        projection,
                        fov_deg,
                        crop_fill_mode,
                        pyramid_levels,
                        bright_start,
                        exposure_comp,
                    } => {
                        let Some(ref mut s) = session else { continue };
                        stitch_engine::rotate_project_views_ypr(
                            &mut s.project,
                            dyaw_deg,
                            dpitch_deg,
                            droll_deg,
                        );
                        if let Err(e) = render_and_emit_preview(
                            s,
                            projection,
                            fov_deg,
                            crop_fill_mode,
                            pyramid_levels,
                            bright_start,
                            true,
                            exposure_comp,
                            current_preview_width,
                            0.1,
                            &send,
                        ) {
                            send(WorkerEvent::Error(format!("{e:#}")));
                        }
                    }

                    WorkerCmd::LoadControlPointPair { view_a, view_b } => {
                        let Some(ref s) = session else { continue };
                        if let (Some(a), Some(b)) = (s.assets.get(view_a), s.assets.get(view_b)) {
                            send(WorkerEvent::ControlPointPairReady {
                                view_a,
                                view_b,
                                label_a: a.label.clone(),
                                label_b: b.label.clone(),
                                img_a: a.image.clone(),
                                img_b: b.image.clone(),
                            });
                        }
                    }

                    WorkerCmd::AddManualControlPoints {
                        points,
                        opts,
                        exposure_comp,
                        preview_proj,
                        preview_fov,
                        crop_fill_mode,
                        pyramid_levels,
                        bright_start,
                    } => {
                        let Some(ref mut s) = session else { continue };
                        for (va, vb, uv_a, uv_b) in points {
                            if va < s.project.views.len() && vb < s.project.views.len() && va != vb {
                                let dim_a = s.assets[va].image.width as f64;
                                let dim_ha = s.assets[va].image.height as f64;
                                let dim_b = s.assets[vb].image.width as f64;
                                let dim_hb = s.assets[vb].image.height as f64;
                                s.project.control_points.push(ControlPoint {
                                    view_a: va as u32,
                                    view_b: vb as u32,
                                    uv_a: [uv_a[0] * dim_a, uv_a[1] * dim_ha],
                                    uv_b: [uv_b[0] * dim_b, uv_b[1] * dim_hb],
                                    weight: 4.0,
                                    kind: ControlPointKind::Normal,
                                });
                            }
                        }
                        let project_backup = s.project.clone();
                        let _ = opts;
                        let solver_cfg = stitch_core::bundle_adjust::SolverConfig::default();
                        match stitch_core::bundle_adjust::solve_bundle_adjustment_with_cancel(
                            &mut s.project,
                            &solver_cfg,
                            Some(&worker_cancel),
                        ) {
                            Ok(ba) => {
                                let prev = s.align_summary.clone();
                                let summary = AlignSummary {
                                    total_keypoints: prev.as_ref().map(|p| p.total_keypoints).unwrap_or(0),
                                    verified_pairs: prev.as_ref().map(|p| p.verified_pairs).unwrap_or(0),
                                    inlier_control_points: s.project.control_points.len(),
                                    connected_views: s.project.views.len(),
                                    stage1_rms_px: ba.initial_rms_px,
                                    final_rms_px: ba.final_rms_px,
                                    solved_focal_px: s
                                        .project
                                        .lenses
                                        .values()
                                        .next()
                                        .map(|l| l.focal_px)
                                        .unwrap_or(2000.0),
                                    solved_radial_abc: s
                                        .project
                                        .lenses
                                        .values()
                                        .next()
                                        .map(|l| l.radial_abc)
                                        .unwrap_or([0.0; 3]),
                                };
                                s.align_summary = Some(summary.clone());
                                send(WorkerEvent::Aligned {
                                    summary,
                                    cards: build_cards(s, true),
                                });
                                let _ = render_and_emit_preview(
                                    s,
                                    preview_proj,
                                    preview_fov,
                                    crop_fill_mode,
                                    pyramid_levels,
                                    bright_start,
                                    true,
                                    exposure_comp,
                                    current_preview_width,
                                    0.4,
                                    &send,
                                );
                            }
                            Err(e) => {
                                s.project = project_backup;
                                send(WorkerEvent::Error(format!("{e:#}")));
                            }
                        }
                    }

                    WorkerCmd::RunBatchQueue {
                        folders,
                        brackets_per_view,
                        bracket_mode,
                        lens_projection,
                        render_opts,
                        export_exr,
                        export_tiff16,
                        export_png,
                        output_srgb,
                        exposure_ev,
                    } => {
                        let total_f = folders.len().max(1);
                        let mut done_folders = 0usize;
                        for (fi, folder) in folders.iter().enumerate() {
                            if worker_cancel.load(Ordering::Relaxed) {
                                break;
                            }
                            let name = folder
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("batch")
                                .to_string();
                            let mut paths: Vec<PathBuf> = std::fs::read_dir(folder)
                                .ok()
                                .into_iter()
                                .flatten()
                                .flatten()
                                .map(|e| e.path())
                                .filter(|p| {
                                    p.extension()
                                        .and_then(|e| e.to_str())
                                        .map(|ext| {
                                            matches!(
                                                ext.to_ascii_lowercase().as_str(),
                                                "dng" | "jpg" | "jpeg" | "png" | "tif" | "tiff" | "exr" | "hdr" | "heic" | "heif" | "hif"
                                            )
                                        })
                                        .unwrap_or(false)
                                })
                                .collect();
                            paths.sort();
                            if paths.is_empty() {
                                continue;
                            }
                            let base_p = fi as f32 / total_f as f32;
                            let span_p = 1.0 / total_f as f32;
                            send(WorkerEvent::Progress {
                                fraction: base_p + 0.02 * span_p,
                                message: format!("Batch [{}/{}]: Loading {name}...", fi + 1, total_f),
                            });
                            let Ok(mut b_sess) = StitchSession::from_images_with_mode(
                                &paths,
                                brackets_per_view,
                                bracket_mode,
                                None,
                                |f, m| {
                                    send(WorkerEvent::Progress {
                                        fraction: base_p + f * 0.25 * span_p,
                                        message: format!("Batch [{}/{} {name}]: {m}", fi + 1, total_f),
                                    });
                                },
                            ) else {
                                continue;
                            };
                            if worker_cancel.load(Ordering::Relaxed) {
                                break;
                            }
                            for l in b_sess.project.lenses.values_mut() {
                                l.projection = lens_projection;
                            }
                            let _ = b_sess.align_and_optimize_cancellable(
                                &AlignOptions::default(),
                                Some(&worker_cancel),
                                |f, m| {
                                send(WorkerEvent::Progress {
                                    fraction: base_p + (0.25 + f * 0.35) * span_p,
                                    message: format!("Batch [{}/{} {name}]: {m}", fi + 1, total_f),
                                });
                            });
                            if worker_cancel.load(Ordering::Relaxed) {
                                break;
                            }
                            let _ = b_sess.solve_exposure_and_seams(
                                true,
                                render_opts.bright_source_start,
                                |_, _| {},
                            );
                            if let Ok(img) = b_sess.render_tiled_linear_cancellable(
                                &render_opts,
                                Some(&worker_cancel),
                                |f, m| {
                                send(WorkerEvent::Progress {
                                    fraction: base_p + (0.60 + f * 0.32) * span_p,
                                    message: format!("Batch [{}/{} {name}]: {m}", fi + 1, total_f),
                                });
                            }) {
                                let stem = folder.join(format!("{name}_stitched"));
                                if export_exr {
                                    let _ = write_exr_rgba32f(&stem.with_extension("exr"), &img);
                                }
                                if export_tiff16 {
                                    let p = stem.with_extension("tif");
                                    if output_srgb {
                                        let _ = write_tonemapped_tiff16(&p, &img, exposure_ev);
                                    } else {
                                        let _ = write_linear_tiff16(&p, &img, exposure_ev);
                                    }
                                }
                                if export_png {
                                    let _ = write_tonemapped_png(
                                        &stem.with_extension("png"),
                                        &img,
                                        exposure_ev,
                                    );
                                }
                                done_folders += 1;
                            }
                        }
                        send(WorkerEvent::ExportComplete {
                            message: if worker_cancel.load(Ordering::Relaxed) {
                                format!("Batch queue cancelled ({done_folders}/{total_f} folders finished).")
                            } else {
                                format!("Batch queue complete: stitched {done_folders}/{total_f} folders.")
                            },
                        });
                    }

                    WorkerCmd::RunFocusStack { opts } => {
                        let Some(ref s) = session else {
                            send(WorkerEvent::Error(
                                "Load 2 or more focus-bracketed frames first.".into(),
                            ));
                            continue;
                        };
                        if s.assets.len() < 2 {
                            send(WorkerEvent::Error(
                                "Focus Stacking requires at least 2 loaded frames.".into(),
                            ));
                            continue;
                        }
                        let frame_count = s.assets.len();
                        send(WorkerEvent::Progress {
                            fraction: 0.10,
                            message: format!(
                                "Aligning focus breathing & fusing {} focus planes ({})...",
                                frame_count,
                                opts.method.label()
                            ),
                        });
                        let frames: Vec<LinearImage> =
                            s.assets.iter().map(|a| a.image.clone()).collect();
                        match stitch_io::focus_stack::merge_focus_stack_with_options(
                            &frames,
                            &opts,
                            |p, msg| {
                                send(WorkerEvent::Progress {
                                    fraction: 0.10 + p * 0.88,
                                    message: msg.to_string(),
                                });
                            },
                        ) {
                            Ok(res) => {
                                send(WorkerEvent::Progress {
                                    fraction: 1.0,
                                    message: format!(
                                        "Focus stack fused ({} planes · {}).",
                                        frame_count,
                                        opts.method.label()
                                    ),
                                });
                                send(WorkerEvent::FocusStackReady {
                                    linear: res.image,
                                    depth_map: res.depth_map,
                                    alignments: res.alignments,
                                    confidences: res.confidences,
                                    frame_count,
                                });
                            }
                            Err(e) => send(WorkerEvent::Error(format!("Focus stack failed: {e:#}"))),
                        }
                    }
                    WorkerCmd::ExportFocusStack {
                        image,
                        path,
                        exposure_ev,
                        is_exr,
                        is_tiff16,
                    } => {
                        send(WorkerEvent::Progress {
                            fraction: 0.35,
                            message: format!("Exporting focus stack to {}...", path.display()),
                        });
                        let res = if is_exr {
                            write_exr_rgba32f(&path, &image)
                        } else if is_tiff16 {
                            write_tonemapped_tiff16(&path, &image, exposure_ev)
                        } else {
                            write_tonemapped_png(&path, &image, exposure_ev)
                        };
                        match res {
                            Ok(()) => send(WorkerEvent::ExportComplete {
                                message: format!("Focus stack saved to {}", path.display()),
                            }),
                            Err(e) => send(WorkerEvent::Error(format!("Export failed: {e:#}"))),
                        }
                    }
                    WorkerCmd::ExportFull {
                        render_opts,
                        post_edits,
                        out_exr,
                        out_hdr,
                        out_tiff16,
                        out_psd,
                        out_png,
                        out_web,
                        exposure_ev,
                        output_srgb,
                    } => {
                        let Some(ref mut s) = session else {
                            send(WorkerEvent::Error("No active session to export.".into()));
                            continue;
                        };
                        s.project.post_edits = post_edits.clone();
                        if s.seam_labels.is_empty()
                            && let Err(e) = s.solve_exposure_and_seams(true, render_opts.bright_source_start, |f, m| {
                                send(WorkerEvent::Progress {
                                    fraction: f * 0.15,
                                    message: m.to_string(),
                                });
                            })
                        {
                            send(WorkerEvent::Error(format!("{e:#}")));
                            continue;
                        }
                        if worker_cancel.load(Ordering::Relaxed) {
                            send(WorkerEvent::ExportComplete {
                                message: "Export cancelled.".into(),
                            });
                            continue;
                        }
                        match s.render_tiled_linear_cancellable(
                            &render_opts,
                            Some(&worker_cancel),
                            |f, m| {
                            send(WorkerEvent::Progress {
                                fraction: 0.10 + f * 0.58,
                                message: m.to_string(),
                            });
                        }) {
                            Ok(mut img) => {
                                if worker_cancel.load(Ordering::Relaxed) {
                                    send(WorkerEvent::ExportComplete {
                                        message: "Export cancelled.".into(),
                                    });
                                    continue;
                                }
                                // Replay non-destructive Gen Fill, Clone Stamp, and Manual Crop onto full-res export!
                                if !post_edits.genfill_ops.is_empty()
                                    || !post_edits.retouch_strokes.is_empty()
                                    || post_edits.manual_crop_uv.is_some()
                                {
                                    stitch_engine::apply_post_edits(
                                        &mut img,
                                        &post_edits,
                                        Some(&worker_cancel),
                                        |f, m| {
                                            send(WorkerEvent::Progress {
                                                fraction: 0.68 + f * 0.12,
                                                message: m.to_string(),
                                            });
                                        },
                                    );
                                }
                                if worker_cancel.load(Ordering::Relaxed) {
                                    send(WorkerEvent::ExportComplete {
                                        message: "Export cancelled.".into(),
                                    });
                                    continue;
                                }
                                let mut exported = Vec::new();
                                if let Some(ref p) = out_exr {
                                    send(WorkerEvent::Progress {
                                        fraction: 0.82,
                                        message: format!("Writing 32-bit EXR {}...", p.display()),
                                    });
                                    if let Err(e) = write_exr_rgba32f(p, &img) {
                                        send(WorkerEvent::Error(format!("{e:#}")));
                                        continue;
                                    }
                                    exported.push(p.display().to_string());
                                }
                                if let Some(ref p) = out_hdr {
                                    send(WorkerEvent::Progress {
                                        fraction: 0.86,
                                        message: format!("Writing Radiance HDR {}...", p.display()),
                                    });
                                    if let Err(e) = write_radiance_hdr(p, &img) {
                                        send(WorkerEvent::Error(format!("{e:#}")));
                                        continue;
                                    }
                                    exported.push(p.display().to_string());
                                }
                                if let Some(ref p) = out_tiff16 {
                                    send(WorkerEvent::Progress {
                                        fraction: 0.90,
                                        message: format!(
                                            "Writing 16-bit {} TIFF {}...",
                                            if output_srgb { "sRGB" } else { "Linear" },
                                            p.display()
                                        ),
                                    });
                                    let tiff_res = if output_srgb {
                                        write_tonemapped_tiff16(p, &img, exposure_ev)
                                    } else {
                                        write_linear_tiff16(p, &img, exposure_ev)
                                    };
                                    if let Err(e) = tiff_res {
                                        send(WorkerEvent::Error(format!("{e:#}")));
                                        continue;
                                    }
                                    exported.push(p.display().to_string());
                                }
                                if let Some(ref p) = out_psd {
                                    send(WorkerEvent::Progress {
                                        fraction: 0.93,
                                        message: format!("Writing layered PSD {}...", p.display()),
                                    });
                                    if let Err(e) = s.export_layered_psd(&img, &render_opts, p, exposure_ev, |_, _| {}) {
                                        send(WorkerEvent::Error(format!("{e:#}")));
                                        continue;
                                    }
                                    exported.push(p.display().to_string());
                                }
                                if let Some(ref p) = out_png {
                                    send(WorkerEvent::Progress {
                                        fraction: 0.94,
                                        message: format!("Writing ACES PNG {}...", p.display()),
                                    });
                                    if let Err(e) = write_tonemapped_png(p, &img, exposure_ev) {
                                        send(WorkerEvent::Error(format!("{e:#}")));
                                        continue;
                                    }
                                    exported.push(p.display().to_string());
                                    if let Some(ref w) = out_web {
                                        let img_name = p
                                            .file_name()
                                            .and_then(|n| n.to_str())
                                            .unwrap_or("panorama.png");
                                        let _ = write_web_viewer_html(w, img_name, "RustORamaGUI Panorama");
                                        exported.push(w.display().to_string());
                                    }
                                }
                                send(WorkerEvent::Progress {
                                    fraction: 1.0,
                                    message: "Export complete.".into(),
                                });
                                send(WorkerEvent::ExportComplete {
                                    message: format!("Exported: {}", exported.join(", ")),
                                });
                            }
                            Err(e) => send(WorkerEvent::Error(format!("{e:#}"))),
                        }
                    }
                }
                    }
                }));
                match panic_res {
                    Ok(()) => break, // Channel closed normally on app exit
                    Err(payload) => {
                        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                            (*s).to_string()
                        } else if let Some(s) = payload.downcast_ref::<String>() {
                            s.clone()
                        } else {
                            "unknown panic".to_string()
                        };
                        send(WorkerEvent::Error(format!(
                            "Background worker recovered from internal panic: {msg}"
                        )));
                    }
                }
            }
        });

        Self {
            tx: cmd_tx,
            rx: evt_rx,
            cancel_flag,
        }
    }
}

fn build_cards(s: &StitchSession, aligned: bool) -> Vec<FrameCardInfo> {
    s.assets
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let v = &s.project.views[i];
            let (y, p, r) = stitch_core::model::quaternion_to_ypr_radians(&v.pose.cam_to_world);
            FrameCardInfo {
                label: a.label.clone(),
                dims: [a.image.width, a.image.height],
                focal_mm: a.exif.focal_length_mm.or(a.exif.focal_length_35mm),
                ev_offset: v.pose.exposure_ev_offset,
                ypr_deg: [y.to_degrees(), p.to_degrees(), r.to_degrees()],
                enabled: v.enabled,
                aligned: aligned && v.enabled,
                bracket_count: a.paths.len().max(1),
                thumb_dims: a.thumb_dims,
                thumb_rgba8: a.thumb_rgba8.clone(),
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn render_and_emit_preview(
    s: &mut StitchSession,
    projection: OutputProjection,
    fov_deg: [f64; 2],
    crop_fill_mode: CropFillMode,
    pyramid_levels: usize,
    bright_start: f32,
    recompute_seams: bool,
    exposure_comp: bool,
    preview_width: u32,
    base_prog: f32,
    send: &impl Fn(WorkerEvent),
) -> anyhow::Result<()> {
    if recompute_seams {
        s.solve_exposure_and_seams(exposure_comp, bright_start, |f, m| {
            send(WorkerEvent::Progress {
                fraction: base_prog + f * (1.0 - base_prog) * 0.45,
                message: m.to_string(),
            });
        })?;
    }

    // When AutoCrop is selected, tighten the preview FoV to the actual covered angular span
    let effective_fov = if crop_fill_mode == CropFillMode::AutoCrop
        && projection == OutputProjection::Equirectangular
    {
        s.covered_fov_deg()
    } else {
        fov_deg
    };

    let aspect = (effective_fov[1] / effective_fov[0].max(1.0)).clamp(0.22, 1.0);
    let pw = ((preview_width.clamp(1024, 8192) + 15) / 16) * 16;
    let ph = ((pw as f64 * aspect).round() as u32).clamp(384, 4096);
    let ph = ((ph / 16) * 16).max(256);

    let mut linear = s.render_tiled_linear(
        &RenderOptions {
            width: pw,
            height: ph,
            projection,
            fov_deg: effective_fov,
            tile_size: 1024,
            pyramid_levels: pyramid_levels.clamp(2, 6),
            bright_source_start: bright_start,
            bright_source_full: bright_start * 4.0,
            crop_valid: false,
            crop_fill_mode: CropFillMode::FullCanvas,
        },
        |f, m| {
            send(WorkerEvent::Progress {
                fraction: base_prog + (0.45 + f * 0.5) * (1.0 - base_prog),
                message: m.to_string(),
            });
        },
    )?;

    if crop_fill_mode == CropFillMode::AutoCropGenFill {
        stitch_engine::fill_missing_linear_pyramid(&mut linear);
    }

    // Precompute crisp 1px dashed cyan seam overlay mask + per-pixel winning view label grid
    let label_grid =
        s.compute_preview_label_grid(linear.width, linear.height, projection, effective_fov);
    let mut dummy_rgba = vec![0u8; (linear.width * linear.height * 4) as usize];
    s.overlay_seams_rgba8(&mut dummy_rgba, linear.width, linear.height, projection, effective_fov);
    let seam_overlay_mask: Vec<u8> = dummy_rgba
        .chunks_exact(4)
        .map(|px| if px[3] > 0 { 1 } else { 0 })
        .collect();

    send(WorkerEvent::Progress {
        fraction: 1.0,
        message: "Preview ready.".into(),
    });
    send(WorkerEvent::PreviewReady {
        linear,
        effective_fov_deg: effective_fov,
        seam_overlay_mask,
        label_grid,
        cards: build_cards(s, true),
    });
    Ok(())
}
