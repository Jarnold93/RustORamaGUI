#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! RustORamaGUI — GPU Panorama & 32-bit HDRI Stitching Studio.

mod theme;
mod modals;
mod vfx_ui;
mod worker;

use eframe::egui::{
    self, Align, Align2, Color32, ColorImage, CornerRadius, FontId, Frame, Layout, Margin, Pos2,
    Rect, RichText, ScrollArea, Sense, Stroke, TextureHandle, TextureOptions, Vec2,
};
use rayon::prelude::*;
use std::path::PathBuf;

use stitch_core::model::{LensProjection, OutputProjection};
use stitch_engine::{AlignOptions, AlignSummary, BracketMode, CropFillMode, RenderOptions};
use stitch_io::{LinearImage, SceneGamut, ToneMapMode};

use theme::{
    ACCENT_AMBER, ACCENT_AMBER_DARK, ACCENT_CYAN, BG_CARD, BG_ELEVATED, BG_OBSIDIAN, BG_VIEWPORT,
    BORDER_SLATE, TEXT_MUTED, TEXT_PRIMARY, apply_carbon_theme, card_frame, draw_aligned_check,
    draw_animated_aperture_progress, draw_rustorama_logo, draw_rustorama_wordmark, toggle_switch,
};
use worker::{FrameCardInfo, WorkerCmd, WorkerEvent, WorkerHandle};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkspaceTab {
    Ingest,
    Align,
    Seams,
    Render,
    Vfx,
}

impl WorkspaceTab {
    const SIMPLE_TABS: [WorkspaceTab; 4] = [
        WorkspaceTab::Ingest,
        WorkspaceTab::Align,
        WorkspaceTab::Seams,
        WorkspaceTab::Render,
    ];
    const VFX_TABS: [WorkspaceTab; 5] = [
        WorkspaceTab::Ingest,
        WorkspaceTab::Align,
        WorkspaceTab::Seams,
        WorkspaceTab::Render,
        WorkspaceTab::Vfx,
    ];
    fn label(self) -> &'static str {
        match self {
            Self::Ingest => "Ingest",
            Self::Align => "Align",
            Self::Seams => "Blend",
            Self::Render => "Render",
            Self::Vfx => "VFX",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewportBrushTool {
    None,
    GenFillSample, // Red brush: area to sample texture/color from
    GenFillTarget, // Green brush: area to fill
    CloneStamp,    // Alt+Click sets source, drag stamps out birds/dust/errors
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskShapeTool {
    Brush,
    Rect,
    Circle,
    Lasso,
}

struct EditUndoState {
    linear: Option<LinearImage>,
    sample_mask: Vec<u8>,
    target_mask: Vec<u8>,
}

fn lens_projection_label(p: LensProjection) -> &'static str {
    match p {
        LensProjection::Rectilinear => "Rectilinear",
        LensProjection::EquidistantFisheye => "Equidistant Fisheye",
        LensProjection::EquisolidFisheye => "Equisolid Fisheye",
        LensProjection::StereographicFisheye => "Stereographic Fisheye",
    }
}

const IMAGE_EXTENSIONS: &[&str] = &[
    "jpg", "jpeg", "png", "tif", "tiff", "exr", "hdr", "webp", "heic", "heif", "hif",
    "dng", "arw", "cr2", "cr3", "nef", "raf", "orf", "rw2", "pef", "srw",
];

fn find_boat_demo_paths() -> Vec<PathBuf> {
    let mut search_roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        search_roots.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..4 {
            if let Some(d) = dir {
                search_roots.push(d.clone());
                dir = d.parent().map(|p| p.to_path_buf());
            } else {
                break;
            }
        }
    }
    for root in search_roots {
        let boat_dir = root.join("test_data").join("boat");
        let paths: Vec<PathBuf> = (1..=6)
            .map(|i| boat_dir.join(format!("boat{i}.jpg")))
            .filter(|p| p.exists())
            .collect();
        if paths.len() >= 2 {
            return paths;
        }
    }
    Vec::new()
}

fn load_app_icon() -> Option<std::sync::Arc<egui::IconData>> {
    let img = image::load_from_memory(include_bytes!("../assets/rustorama_icon.png")).ok()?;
    let rgba = img.to_rgba8();
    let (width, height) = rgba.dimensions();
    Some(std::sync::Arc::new(egui::IconData {
        rgba: rgba.into_raw(),
        width,
        height,
    }))
}

struct RustORamaApp {
    worker: WorkerHandle,
    project_name: String,
    active_tab: WorkspaceTab,
    gpu_badge: String,

    // Loaded frames & filmstrip thumbnails
    frames: Vec<FrameCardInfo>,
    thumb_textures: Vec<TextureHandle>,
    selected_frame: Option<usize>,
    scroll_to_selected_thumb: bool,
    brackets_per_view: usize,
    bracket_mode: BracketMode,

    // Ingest / Lens Settings (progressive disclosure)
    lens_projection: LensProjection,
    use_manual_focal: bool,
    manual_focal_px: f64,

    // Alignment & Lens state
    align_summary: Option<AlignSummary>,
    focal_px: f64,
    radial_abc: [f64; 3],
    solved_radial_abc: [f64; 3],
    optimize_distortion: bool,
    optimize_principal: bool,
    prune_threshold_px: f64,
    lowe_ratio: f32,

    // Viewport & Preview state
    preview_linear: Option<LinearImage>,
    preview_effective_fov_deg: [f64; 2],
    preview_rgba8_cache: Vec<u8>,
    preview_seam_mask: Vec<u8>,
    preview_label_grid: Vec<u16>,
    preview_texture: Option<TextureHandle>,
    preview_dirty_tonemap: bool,
    viewport_res_mode: ViewportResMode,
    active_preview_width: u32,
    zoom_debounce_until: Option<f64>,

    // Interactive 360° spherical look-around viewer (Keystone-style)
    look360_mode: bool,
    look360_yaw: f32,
    look360_pitch: f32,
    look360_fov_deg: f32,
    look360_texture: Option<TextureHandle>,
    look360_dirty: bool,

    // Full-resolution source frame inspector window (opened on filmstrip double-click)
    inspect_open: bool,
    inspect_view_idx: Option<usize>,
    inspect_label: String,
    inspect_linear: Option<LinearImage>,
    inspect_texture: Option<TextureHandle>,
    inspect_before_linear: Option<LinearImage>,
    inspect_before_texture: Option<TextureHandle>,
    inspect_ab_enabled: bool,
    inspect_ab_split: f32,
    inspect_ev: f32,
    inspect_zoom: f32,
    inspect_pan: Vec2,
    inspect_dirty: bool,
    projection: OutputProjection,
    fov_deg: [f64; 2],
    exposure_ev: f32,
    scene_gamut: SceneGamut,
    tonemap: ToneMapMode,
    show_seams: bool,
    zoom: f32,
    pan: Vec2,

    // Photometric & Blending
    exposure_comp: bool,
    wb_comp: bool,
    vignetting_comp: bool,
    pyramid_levels: usize,
    bright_source_start: f32,
    crop_fill_mode: CropFillMode,

    // Manual interactive crop box (Photoshop-style corner handles in normalized UV [l, t, r, b])
    manual_crop_uv: [f32; 4],
    crop_drag_handle: Option<usize>,

    // GPU-shader tonemapper + HDR inspection (False-Color / Clipping Zebra / Live Pixel Readout)
    gpu_tonemapper: Option<stitch_gpu::GpuTonemapper>,
    preview_linear_gen: u64,
    hdr_overlay_mode: u32, // 0=Off, 1=False-Color EV, 2=Clipping Zebra
    hover_pixel_info: Option<([f32; 3], f32)>,

    // Non-destructive post-stitch edits replayed onto 16K/30K exports & saved in .rustorama projects
    post_edits: stitch_core::model::PostEditStack,

    // Independent RAW Sensor Denoise controls
    denoise_luma: f32,
    denoise_chroma: f32,

    // Focus Stacking (Depth-of-Field) state & dedicated Focus Mode
    focus_mode: bool,
    focus_opts: stitch_io::focus_stack::FocusStackOptions,
    focus_depth_map: Vec<u8>,
    focus_frame_count: usize,
    focus_alignments: Vec<(f32, f32, f32)>,
    focus_confidences: Vec<f32>,
    show_focus_map: bool,

    // Interactive Horizon / Yaw-Pitch-Roll Straightener
    horizon_ypr_deg: [f64; 3],
    horizon_drag_mode: bool,

    // Nadir / Zenith Rectilinear Tripod Patcher modal
    pole_patch_open: bool,
    pole_is_zenith: bool,
    pole_patch_linear: Option<LinearImage>,
    pole_patch_tex: Option<TextureHandle>,
    pole_patch_dirty: bool,
    pole_clone_src: Option<[f32; 2]>,
    pole_clone_off: Option<[f32; 2]>,

    // Manual Control Point Editor modal
    cp_open: bool,
    cp_view_a: usize,
    cp_view_b: usize,
    cp_label_a: String,
    cp_label_b: String,
    cp_img_a: Option<LinearImage>,
    cp_img_b: Option<LinearImage>,
    cp_tex_a: Option<TextureHandle>,
    cp_tex_b: Option<TextureHandle>,
    cp_pending_a: Option<[f64; 2]>,
    cp_pairs: Vec<(usize, usize, [f64; 2], [f64; 2])>,

    // Batch Folder Queue
    batch_folders: Vec<PathBuf>,

    // Simple vs VFX Studio Mode (top-left toggle)
    vfx_mode: bool,
    vfx_sun_analysis: Option<stitch_engine::vfx::SunAnalysis>,
    vfx_sun_target_ev: f32,
    vfx_sensor: stitch_engine::vfx::CinemaSensor,
    vfx_focal_mm: f32,
    vfx_aspect: f32,
    lookdev_open: bool,
    lookdev_yaw_rad: f32,
    lookdev_tex: Option<TextureHandle>,
    lookdev_dirty: bool,
    vfx_mesh_preset: stitch_engine::mesh_viewer::LookdevMeshPreset,
    vfx_mesh: stitch_engine::mesh_viewer::LookdevMesh,
    vfx_stage_params: stitch_engine::mesh_viewer::LookdevStageParams,
    vfx_stage_tex: Option<TextureHandle>,
    vfx_stage_dirty: bool,
    vfx_macbeth_cal: Option<stitch_engine::vfx::MacbethCalibration>,

    // Brush-guided Generative Fill (Red = Sample, Green = Fill) & Clone Stamp Retouch
    brush_tool: ViewportBrushTool,
    mask_shape: MaskShapeTool,
    brush_radius_px: f32,
    brush_hardness: f32,
    clone_feather: f32,
    clone_source_uv: Option<[f32; 2]>,
    clone_stroke_offset_uv: Option<[f32; 2]>,
    marquee_start_uv: Option<[f32; 2]>,
    marquee_erasing: bool,
    lasso_points_uv: Vec<[f32; 2]>,
    genfill_sample_mask: Vec<u8>,
    genfill_target_mask: Vec<u8>,
    undo_stack: Vec<EditUndoState>,

    // Output Settings
    output_res_idx: usize,
    output_gamut: OutputGamut,
    custom_width: u32,
    custom_height: u32,
    tile_size: u32,
    export_exr: bool,
    export_hdr: bool,
    export_tiff16: bool,
    export_psd: bool,
    export_png: bool,
    export_web: bool,

    // Progress & Status
    busy: bool,
    progress: f32,
    status_msg: String,
    last_error: Option<String>,

    // Optional automated screenshot / demo video capture
    screenshot_path: Option<PathBuf>,
    screenshot_countdown: u8,
    screenshot_requested: bool,
    record_demo_dir: Option<PathBuf>,
    record_focus_demo_dir: Option<PathBuf>,
    focus_demo_sources: Vec<LinearImage>,
    focus_demo_merged: Option<LinearImage>,
    record_frame_idx: usize,
    record_waiting_shot: bool,
    record_settle_ticks: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputGamut {
    Linear,
    Srgb,
}

impl OutputGamut {
    fn label(self) -> &'static str {
        match self {
            Self::Linear => "Linear (Scene-Referred)",
            Self::Srgb => "sRGB (Display)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewportResMode {
    Preview,
    Adaptive,
    Full,
}

impl ViewportResMode {
    const ALL: [ViewportResMode; 3] = [
        ViewportResMode::Preview,
        ViewportResMode::Adaptive,
        ViewportResMode::Full,
    ];

    fn menu_label(self) -> &'static str {
        match self {
            Self::Preview => "Preview (2K)",
            Self::Adaptive => "Adaptive (Zoom)",
            Self::Full => "High Res (8K)",
        }
    }
}

const RES_PRESETS: [([u32; 2], &str); 6] = [
    ([2048, 1024], "2K (2048 × 1024)"),
    ([4096, 2048], "4K (4096 × 2048)"),
    ([8192, 4096], "8K (8192 × 4096)"),
    ([16384, 8192], "16K HDRI (16384 × 8192)"),
    ([30000, 15000], "30K Backplate (30000 × 15000)"),
    ([0, 0], "Custom..."),
];

impl RustORamaApp {
    fn new(
        cc: &eframe::CreationContext<'_>,
        startup_paths: Vec<PathBuf>,
        startup_project: Option<PathBuf>,
        screenshot_path: Option<PathBuf>,
        record_demo_dir: Option<PathBuf>,
        record_focus_demo_dir: Option<PathBuf>,
    ) -> Self {
        apply_carbon_theme(&cc.egui_ctx);
        let worker = WorkerHandle::spawn(cc.egui_ctx.clone());
        let gpu_tonemapper = stitch_gpu::GpuContext::new_blocking()
            .ok()
            .map(|g| stitch_gpu::GpuTonemapper::new(g.device, g.queue));

        let mut app = Self {
            worker,
            project_name: "Untitled.rustorama".to_string(),
            active_tab: WorkspaceTab::Seams,
            gpu_badge: "GPU Compute · 32-bit Linear".to_string(),
            frames: Vec::new(),
            thumb_textures: Vec::new(),
            selected_frame: None,
            scroll_to_selected_thumb: false,
            brackets_per_view: 1,
            bracket_mode: BracketMode::HdrLinear,
            lens_projection: LensProjection::Rectilinear,
            use_manual_focal: false,
            manual_focal_px: 3000.0,
            align_summary: None,
            focal_px: 0.0,
            radial_abc: [0.0; 3],
            solved_radial_abc: [0.0; 3],
            optimize_distortion: true,
            optimize_principal: false,
            prune_threshold_px: 5.0,
            lowe_ratio: 0.78,
            preview_linear: None,
            preview_effective_fov_deg: [360.0, 180.0],
            preview_rgba8_cache: Vec::new(),
            preview_seam_mask: Vec::new(),
            preview_label_grid: Vec::new(),
            preview_texture: None,
            preview_dirty_tonemap: false,
            viewport_res_mode: ViewportResMode::Adaptive,
            active_preview_width: 2048,
            zoom_debounce_until: None,
            look360_mode: false,
            look360_yaw: 0.0,
            look360_pitch: 0.0,
            look360_fov_deg: 90.0,
            look360_texture: None,
            look360_dirty: true,
            inspect_open: false,
            inspect_view_idx: None,
            inspect_label: String::new(),
            inspect_linear: None,
            inspect_texture: None,
            inspect_before_linear: None,
            inspect_before_texture: None,
            inspect_ab_enabled: false,
            inspect_ab_split: 0.5,
            inspect_ev: 0.0,
            inspect_zoom: 1.0,
            inspect_pan: Vec2::ZERO,
            inspect_dirty: false,
            projection: OutputProjection::Equirectangular,
            fov_deg: [360.0, 180.0],
            exposure_ev: 0.0,
            scene_gamut: SceneGamut::LinearSrgb,
            tonemap: ToneMapMode::Srgb,
            show_seams: true,
            zoom: 1.0,
            pan: Vec2::ZERO,
            exposure_comp: true,
            wb_comp: false,
            vignetting_comp: true,
            pyramid_levels: 6,
            bright_source_start: 16.0,
            crop_fill_mode: CropFillMode::AutoCrop,
            manual_crop_uv: [0.0, 0.0, 1.0, 1.0],
            crop_drag_handle: None,
            gpu_tonemapper,
            preview_linear_gen: 1,
            hdr_overlay_mode: 0,
            hover_pixel_info: None,
            post_edits: stitch_core::model::PostEditStack::default(),
            denoise_luma: 1.0,
            denoise_chroma: 1.45,
            focus_mode: false,
            focus_opts: stitch_io::focus_stack::FocusStackOptions::default(),
            focus_depth_map: Vec::new(),
            focus_frame_count: 0,
            focus_alignments: Vec::new(),
            focus_confidences: Vec::new(),
            show_focus_map: false,
            horizon_ypr_deg: [0.0; 3],
            horizon_drag_mode: false,
            pole_patch_open: false,
            pole_is_zenith: false,
            pole_patch_linear: None,
            pole_patch_tex: None,
            pole_patch_dirty: false,
            pole_clone_src: None,
            pole_clone_off: None,
            cp_open: false,
            cp_view_a: 0,
            cp_view_b: 1,
            cp_label_a: String::new(),
            cp_label_b: String::new(),
            cp_img_a: None,
            cp_img_b: None,
            cp_tex_a: None,
            cp_tex_b: None,
            cp_pending_a: None,
            cp_pairs: Vec::new(),
            batch_folders: Vec::new(),
            vfx_mode: false,
            vfx_sun_analysis: None,
            vfx_sun_target_ev: 11.0,
            vfx_sensor: stitch_engine::vfx::CinemaSensor::ArriAlexa35,
            vfx_focal_mm: 35.0,
            vfx_aspect: 2.39,
            lookdev_open: false,
            lookdev_yaw_rad: 0.0,
            lookdev_tex: None,
            lookdev_dirty: true,
            vfx_mesh_preset: stitch_engine::mesh_viewer::LookdevMeshPreset::TorusKnot,
            vfx_mesh: stitch_engine::mesh_viewer::LookdevMesh::procedural_torus_knot(),
            vfx_stage_params: stitch_engine::mesh_viewer::LookdevStageParams::default(),
            vfx_stage_tex: None,
            vfx_stage_dirty: true,
            vfx_macbeth_cal: None,
            brush_tool: ViewportBrushTool::None,
            mask_shape: MaskShapeTool::Brush,
            brush_radius_px: 36.0,
            brush_hardness: 0.75,
            clone_feather: 0.45,
            clone_source_uv: None,
            clone_stroke_offset_uv: None,
            marquee_start_uv: None,
            marquee_erasing: false,
            lasso_points_uv: Vec::new(),
            genfill_sample_mask: Vec::new(),
            genfill_target_mask: Vec::new(),
            undo_stack: Vec::new(),
            output_res_idx: 1,
            output_gamut: OutputGamut::Linear,
            custom_width: 4096,
            custom_height: 2048,
            tile_size: 1024,
            export_exr: true,
            export_hdr: false,
            export_tiff16: false,
            export_psd: false,
            export_png: true,
            export_web: false,
            busy: false,
            progress: 0.0,
            status_msg: "Ready — drop images or click Open Images".to_string(),
            last_error: None,
            screenshot_path,
            screenshot_countdown: 4,
            screenshot_requested: false,
            record_demo_dir,
            record_focus_demo_dir: record_focus_demo_dir.clone(),
            focus_demo_sources: Vec::new(),
            focus_demo_merged: None,
            record_frame_idx: 0,
            record_waiting_shot: false,
            record_settle_ticks: 2,
        };

        if let Some(proj) = startup_project {
            app.load_project(proj);
        } else if !startup_paths.is_empty() {
            if record_focus_demo_dir.is_some() {
                // Pre-load source planes for silky 24 fps Focus Stack demo choreography
                let mut imgs = Vec::new();
                for p in &startup_paths {
                    if let Ok(im) = stitch_io::load_linear_image(p) {
                        imgs.push(im);
                    }
                }
                if let Some(first) = imgs.first() {
                    app.preview_linear = Some(first.clone());
                    app.preview_linear_gen = app.preview_linear_gen.wrapping_add(1);
                    app.preview_dirty_tonemap = true;
                }
                app.focus_demo_sources = imgs;
                app.focus_mode = true;
                app.vfx_mode = false;
                app.load_images(startup_paths, false);
            } else {
                app.load_images(startup_paths, true);
            }
        }

        app
    }

    /// Fast partial GPU texture upload for 60 FPS Clone Stamp strokes (updates only the touched dab!).
    fn patch_preview_texture_region(&mut self, x0: usize, y0: usize, x1: usize, y1: usize) {
        let (Some(lin), Some(tex)) = (self.preview_linear.as_ref(), self.preview_texture.as_mut()) else {
            return;
        };
        let w = lin.width as usize;
        let h = lin.height as usize;
        let x0 = x0.min(w.saturating_sub(1));
        let y0 = y0.min(h.saturating_sub(1));
        let x1 = x1.min(w.saturating_sub(1));
        let y1 = y1.min(h.saturating_sub(1));
        if x1 < x0 || y1 < y0 {
            return;
        }
        let rw = x1 - x0 + 1;
        let rh = y1 - y0 + 1;
        let sub_lin = LinearImage {
            width: rw as u32,
            height: rh as u32,
            pixels: lin.crop_subrect(x0 as u32, y0 as u32, rw as u32, rh as u32),
        };
        let rgba = sub_lin.to_tonemapped_rgba8_gamuts(self.exposure_ev, self.scene_gamut, self.tonemap);
        if self.preview_rgba8_cache.len() == w * h * 4 {
            for ry in 0..rh {
                let src_off = ry * rw * 4;
                let dst_off = ((y0 + ry) * w + x0) * 4;
                self.preview_rgba8_cache[dst_off..dst_off + rw * 4]
                    .copy_from_slice(&rgba[src_off..src_off + rw * 4]);
            }
        }
        let cimg = ColorImage::from_rgba_unmultiplied([rw, rh], &rgba);
        tex.set_partial([x0, y0], cimg, TextureOptions::LINEAR);
        self.look360_dirty = true;
    }

    /// Crops `preview_linear` (and associated masks/label grid) to `manual_crop_uv` immediately.
    fn apply_manual_crop_now(&mut self) {
        let Some(ref lin) = self.preview_linear else {
            return;
        };
        let w = lin.width;
        let h = lin.height;
        let [l, t, r, b] = self.manual_crop_uv;
        let x0 = (l.clamp(0.0, 0.98) * w as f32).round() as u32;
        let y0 = (t.clamp(0.0, 0.98) * h as f32).round() as u32;
        let x1 = (r.clamp(0.02, 1.0) * w as f32).round() as u32;
        let y1 = (b.clamp(0.02, 1.0) * h as f32).round() as u32;
        if x1 <= x0 + 16 || y1 <= y0 + 16 {
            return;
        }
        let cw = x1 - x0;
        let ch = y1 - y0;
        let cropped = LinearImage {
            width: cw,
            height: ch,
            pixels: lin.crop_subrect(x0, y0, cw, ch),
        };
        self.push_undo(true);
        let n_new = (cw * ch) as usize;
        self.preview_linear = Some(cropped);
        self.preview_seam_mask.clear();
        self.preview_label_grid.clear();
        self.genfill_sample_mask = vec![0u8; n_new];
        self.genfill_target_mask = vec![0u8; n_new];
        self.manual_crop_uv = [0.0, 0.0, 1.0, 1.0];
        self.post_edits.manual_crop_uv = Some([l, t, r, b]);
        self.preview_linear_gen = self.preview_linear_gen.wrapping_add(1);
        self.custom_width = cw;
        self.custom_height = ch;
        self.output_res_idx = 5; // Custom...
        self.preview_dirty_tonemap = true;
        self.look360_dirty = true;
        self.status_msg = format!("Applied manual crop ({cw} × {ch} px).");
    }

    fn push_undo(&mut self, include_linear: bool) {
        if self.undo_stack.len() >= 15 {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(EditUndoState {
            linear: if include_linear {
                self.preview_linear.clone()
            } else {
                None
            },
            sample_mask: self.genfill_sample_mask.clone(),
            target_mask: self.genfill_target_mask.clone(),
        });
    }

    fn pop_undo(&mut self) {
        if let Some(prev) = self.undo_stack.pop() {
            if let Some(lin) = prev.linear {
                self.preview_linear = Some(lin);
            }
            if !prev.sample_mask.is_empty() {
                self.genfill_sample_mask = prev.sample_mask;
            }
            if !prev.target_mask.is_empty() {
                self.genfill_target_mask = prev.target_mask;
            }
            self.preview_dirty_tonemap = true;
            self.status_msg = "Undid last brush / retouch edit (Ctrl+Z).".into();
        }
    }

    fn load_images(&mut self, paths: Vec<PathBuf>, auto_align: bool) {
        if paths.is_empty() {
            return;
        }
        if let Some(parent) = paths[0]
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
        {
            self.project_name = format!("{parent}_HDRI.rustorama");
        }
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
        self.zoom_debounce_until = None;
        self.busy = true;
        self.progress = 0.02;
        self.last_error = None;
        self.status_msg = format!("Loading {} image(s)...", paths.len());
        let _ = self.worker.tx.send(WorkerCmd::LoadImages {
            paths,
            brackets_per_view: self.brackets_per_view,
            bracket_mode: self.bracket_mode,
            focal_override: self.use_manual_focal.then_some(self.manual_focal_px),
            lens_projection: self.lens_projection,
            auto_align,
            preview_proj: self.projection,
            preview_fov: self.fov_deg,
            crop_fill_mode: self.crop_fill_mode,
            exposure_comp: self.exposure_comp,
            pyramid_levels: self.pyramid_levels,
            bright_start: self.bright_source_start,
        });
    }

    fn load_project(&mut self, path: PathBuf) {
        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            self.project_name = name.to_string();
        }
        self.busy = true;
        self.progress = 0.05;
        self.last_error = None;
        self.status_msg = format!("Opening project {}...", path.display());
        let _ = self.worker.tx.send(WorkerCmd::LoadProject {
            path,
            crop_fill_mode: self.crop_fill_mode,
            exposure_comp: self.exposure_comp,
            pyramid_levels: self.pyramid_levels,
            bright_start: self.bright_source_start,
        });
    }

    fn trigger_align(&mut self) {
        if self.frames.len() < 2 || self.busy {
            return;
        }
        self.busy = true;
        self.progress = 0.05;
        self.last_error = None;
        let _ = self.worker.tx.send(WorkerCmd::AlignAndPreview {
            opts: AlignOptions {
                optimize_distortion: self.optimize_distortion,
                optimize_principal: self.optimize_principal,
                prune_threshold_px: self.prune_threshold_px,
                lowe_ratio: self.lowe_ratio,
            },
            exposure_comp: self.exposure_comp,
            preview_proj: self.projection,
            preview_fov: self.fov_deg,
            crop_fill_mode: self.crop_fill_mode,
            pyramid_levels: self.pyramid_levels,
            bright_start: self.bright_source_start,
        });
    }

    fn target_preview_width(&self) -> u32 {
        match self.viewport_res_mode {
            ViewportResMode::Preview => 2048,
            ViewportResMode::Full => 8192,
            ViewportResMode::Adaptive => {
                if self.zoom > 2.5 {
                    8192
                } else if self.zoom > 1.3 {
                    4096
                } else {
                    2048
                }
            }
        }
    }

    fn viewport_res_pill_label(&self) -> String {
        let tag = match self.active_preview_width {
            w if w >= 7680 => "8K",
            w if w >= 3840 => "4K",
            _ => "2K",
        };
        match self.viewport_res_mode {
            ViewportResMode::Preview => "Preview (2K)".to_string(),
            ViewportResMode::Adaptive => format!("Adaptive · {tag}"),
            ViewportResMode::Full => "High Res (8K)".to_string(),
        }
    }

    fn trigger_preview(&mut self, recompute_seams: bool) {
        self.trigger_preview_ex(recompute_seams, false, None);
    }

    fn trigger_preview_ex(
        &mut self,
        recompute_seams: bool,
        fast_progressive: bool,
        width_override: Option<u32>,
    ) {
        if self.frames.is_empty() || self.busy {
            return;
        }
        let target_w = width_override.unwrap_or_else(|| self.target_preview_width());
        self.busy = true;
        self.progress = 0.1;
        self.last_error = None;
        let _ = self.worker.tx.send(WorkerCmd::RenderPreview {
            projection: self.projection,
            fov_deg: self.fov_deg,
            crop_fill_mode: self.crop_fill_mode,
            pyramid_levels: self.pyramid_levels,
            bright_start: self.bright_source_start,
            recompute_seams,
            exposure_comp: self.exposure_comp,
            wb_comp: self.wb_comp,
            vignetting_comp: self.vignetting_comp,
            preview_width: target_w,
            fast_progressive,
        });
    }

    fn resolved_output_dims(&self) -> [u32; 2] {
        let [pw, ph] = RES_PRESETS[self.output_res_idx].0;
        if pw == 0 || ph == 0 {
            [self.custom_width.max(256), self.custom_height.max(128)]
        } else {
            [pw, ph]
        }
    }

    fn trigger_export(&mut self) {
        if self.frames.is_empty() || self.busy {
            return;
        }
        let Some(base_path) = rfd::FileDialog::new()
            .set_title("Export RustORamaGUI Panorama")
            .set_file_name("rustorama_panorama.exr")
            .add_filter("OpenEXR 32-bit Float", &["exr"])
            .save_file()
        else {
            return;
        };

        let out_exr = self.export_exr.then(|| base_path.with_extension("exr"));
        let out_hdr = self.export_hdr.then(|| base_path.with_extension("hdr"));
        let out_tiff16 = self.export_tiff16.then(|| base_path.with_extension("tif"));
        let out_psd = self.export_psd.then(|| base_path.with_extension("psd"));
        let out_png =
            (self.export_png || self.export_web).then(|| base_path.with_extension("png"));
        let out_web = self.export_web.then(|| base_path.with_extension("html"));
        let [w, h] = self.resolved_output_dims();

        self.busy = true;
        self.progress = 0.02;
        self.last_error = None;
        self.status_msg = "Generating GPU tiles...".to_string();

        let _ = self.worker.tx.send(WorkerCmd::ExportFull {
            render_opts: RenderOptions {
                width: w,
                height: h,
                projection: self.projection,
                fov_deg: self.fov_deg,
                tile_size: self.tile_size,
                pyramid_levels: self.pyramid_levels,
                bright_source_start: self.bright_source_start,
                bright_source_full: self.bright_source_start * 4.0,
                crop_valid: self.crop_fill_mode == CropFillMode::AutoCrop,
                crop_fill_mode: self.crop_fill_mode,
            },
            post_edits: self.post_edits.clone(),
            out_exr,
            out_hdr,
            out_tiff16,
            out_psd,
            out_png,
            out_web,
            exposure_ev: self.exposure_ev,
            output_srgb: self.output_gamut == OutputGamut::Srgb,
        });
    }

    fn poll_worker(&mut self, ctx: &egui::Context) {
        while let Ok(evt) = self.worker.rx.try_recv() {
            match evt {
                WorkerEvent::Progress { fraction, message } => {
                    self.progress = fraction.clamp(0.0, 1.0);
                    self.status_msg = message;
                }
                WorkerEvent::GpuInfo {
                    adapter_name,
                    backend,
                } => {
                    let short = adapter_name.replace("NVIDIA GeForce ", "");
                    self.gpu_badge = format!("{short} · {backend} · 32-bit Linear");
                }
                WorkerEvent::FramesLoaded {
                    cards,
                    focal_px,
                    radial_abc,
                } => {
                    self.rebuild_thumbs(ctx, &cards);
                    self.frames = cards;
                    self.focal_px = focal_px;
                    self.radial_abc = radial_abc;
                    self.solved_radial_abc = radial_abc;
                    if self.frames.len() < 2 || self.record_focus_demo_dir.is_some() || self.focus_mode {
                        self.busy = false;
                    }
                }
                WorkerEvent::Aligned { summary, cards } => {
                    self.focal_px = summary.solved_focal_px;
                    self.radial_abc = summary.solved_radial_abc;
                    self.solved_radial_abc = summary.solved_radial_abc;
                    self.align_summary = Some(summary);
                    self.frames = cards;
                }
                WorkerEvent::PreviewReady {
                    linear,
                    effective_fov_deg,
                    seam_overlay_mask,
                    label_grid,
                    cards,
                } => {
                    let n_px = (linear.width * linear.height) as usize;
                    if self.genfill_sample_mask.len() != n_px {
                        self.genfill_sample_mask = vec![0u8; n_px];
                        self.genfill_target_mask = vec![0u8; n_px];
                    }
                    self.active_preview_width = linear.width;
                    self.preview_effective_fov_deg = effective_fov_deg;
                    self.preview_linear = Some(linear);
                    self.preview_linear_gen = self.preview_linear_gen.wrapping_add(1);
                    self.preview_seam_mask = seam_overlay_mask;
                    self.preview_label_grid = label_grid;
                    self.rebuild_thumbs(ctx, &cards);
                    self.frames = cards;
                    self.preview_dirty_tonemap = true;
                    self.look360_dirty = true;
                    self.busy = false;
                    self.progress = 1.0;
                }
                WorkerEvent::FullResFrameReady {
                    view_idx,
                    label,
                    linear,
                } => {
                    let same_frame = self.inspect_open && self.inspect_view_idx == Some(view_idx);
                    self.inspect_view_idx = Some(view_idx);
                    self.inspect_label = label;
                    self.inspect_linear = Some(linear);
                    if !same_frame {
                        self.inspect_ev = self.exposure_ev;
                        self.inspect_zoom = 1.0;
                        self.inspect_pan = Vec2::ZERO;
                        self.inspect_before_linear = None;
                        self.inspect_before_texture = None;
                        self.inspect_ab_enabled = false;
                    }
                    self.inspect_open = true;
                    self.inspect_dirty = true;
                }
                WorkerEvent::GuidedGenFillReady { linear } => {
                    let n_px = (linear.width * linear.height) as usize;
                    self.preview_linear = Some(linear);
                    self.preview_linear_gen = self.preview_linear_gen.wrapping_add(1);
                    self.genfill_sample_mask = vec![0u8; n_px];
                    self.genfill_target_mask = vec![0u8; n_px];
                    self.brush_tool = ViewportBrushTool::None;
                    self.preview_dirty_tonemap = true;
                    self.look360_dirty = true;
                    self.busy = false;
                    self.progress = 1.0;
                    self.status_msg = "Applied Multi-Scale PatchMatch Generative Fill.".into();
                }
                WorkerEvent::ControlPointPairReady {
                    view_a,
                    view_b,
                    label_a,
                    label_b,
                    img_a,
                    img_b,
                } => {
                    self.cp_view_a = view_a;
                    self.cp_view_b = view_b;
                    self.cp_label_a = label_a;
                    self.cp_label_b = label_b;
                    let rgba_a = img_a.to_tonemapped_rgba8_gamuts(self.exposure_ev, self.scene_gamut, self.tonemap);
                    let rgba_b = img_b.to_tonemapped_rgba8_gamuts(self.exposure_ev, self.scene_gamut, self.tonemap);
                    self.cp_tex_a = Some(ctx.load_texture(
                        "cp_frame_a",
                        ColorImage::from_rgba_unmultiplied([img_a.width as usize, img_a.height as usize], &rgba_a),
                        TextureOptions::LINEAR,
                    ));
                    self.cp_tex_b = Some(ctx.load_texture(
                        "cp_frame_b",
                        ColorImage::from_rgba_unmultiplied([img_b.width as usize, img_b.height as usize], &rgba_b),
                        TextureOptions::LINEAR,
                    ));
                    self.cp_img_a = Some(img_a);
                    self.cp_img_b = Some(img_b);
                    self.cp_open = true;
                }
                WorkerEvent::PostEditsLoaded { edits } => {
                    self.post_edits = edits;
                }
                WorkerEvent::FocusStackReady {
                    linear,
                    depth_map,
                    alignments,
                    confidences,
                    frame_count,
                } => {
                    self.busy = false;
                    self.progress = 1.0;
                    let n = (linear.width * linear.height) as usize;
                    let max_breath_pct = alignments
                        .iter()
                        .map(|(s, _, _)| (s - 1.0).abs() * 100.0)
                        .fold(0.0_f32, f32::max);
                    self.preview_linear = Some(linear);
                    self.preview_linear_gen = self.preview_linear_gen.wrapping_add(1);
                    self.preview_seam_mask.clear();
                    self.preview_label_grid.clear();
                    self.selected_frame = None;
                    self.genfill_sample_mask = vec![0u8; n];
                    self.genfill_target_mask = vec![0u8; n];
                    self.focus_depth_map = depth_map;
                    self.focus_frame_count = frame_count;
                    self.focus_alignments = alignments;
                    self.focus_confidences = confidences;
                    self.show_focus_map = false;
                    self.preview_dirty_tonemap = true;
                    self.status_msg = format!(
                        "Focus Stack complete ({frame_count} planes · max focus-breathing shift {max_breath_pct:.2}%)."
                    );
                }
                WorkerEvent::ExportComplete { message } => {
                    self.busy = false;
                    self.progress = 1.0;
                    self.status_msg = message;
                }
                WorkerEvent::Error(err) => {
                    self.busy = false;
                    self.last_error = Some(err.clone());
                    self.status_msg = format!("Error: {err}");
                }
            }
        }

        if self.preview_dirty_tonemap {
            self.rebuild_preview_texture(ctx);
            self.preview_dirty_tonemap = false;
        }
        if self.inspect_dirty {
            if let Some(ref lin) = self.inspect_linear {
                let rgba = lin.to_tonemapped_rgba8_gamuts(self.inspect_ev, self.scene_gamut, self.tonemap);
                let cimg = ColorImage::from_rgba_unmultiplied(
                    [lin.width as usize, lin.height as usize],
                    &rgba,
                );
                self.inspect_texture =
                    Some(ctx.load_texture("rustorama_fullres_inspect", cimg, TextureOptions::LINEAR));
            }
            if let Some(ref before) = self.inspect_before_linear {
                let rgba = before.to_tonemapped_rgba8_gamuts(self.inspect_ev, self.scene_gamut, self.tonemap);
                let cimg = ColorImage::from_rgba_unmultiplied(
                    [before.width as usize, before.height as usize],
                    &rgba,
                );
                self.inspect_before_texture = Some(ctx.load_texture(
                    "rustorama_fullres_inspect_before",
                    cimg,
                    TextureOptions::LINEAR,
                ));
            }
            self.inspect_dirty = false;
        }
    }

    fn rebuild_thumbs(&mut self, ctx: &egui::Context, cards: &[FrameCardInfo]) {
        self.thumb_textures.clear();
        for (i, c) in cards.iter().enumerate() {
            let img = ColorImage::from_rgba_unmultiplied(
                [c.thumb_dims.0 as usize, c.thumb_dims.1 as usize],
                &c.thumb_rgba8,
            );
            let tex = ctx.load_texture(format!("thumb_{i}"), img, TextureOptions::LINEAR);
            self.thumb_textures.push(tex);
        }
    }

    fn rebuild_preview_texture(&mut self, ctx: &egui::Context) {
        let Some(ref linear) = self.preview_linear else {
            return;
        };
        let sg_id = match self.scene_gamut {
            SceneGamut::LinearSrgb => 0u32,
            SceneGamut::AcesCg => 1u32,
            SceneGamut::Rec2020 => 2u32,
        };
        let dg_id = match self.tonemap {
            ToneMapMode::Srgb => 0u32,
            ToneMapMode::DisplayP3 => 1u32,
            ToneMapMode::LinearClamp => 2u32,
            ToneMapMode::AcesFilmic => 3u32,
            ToneMapMode::Reinhard => 4u32,
        };
        let mut rgba = if let Some(ref mut tm) = self.gpu_tonemapper {
            tm.tonemap_blocking(
                linear.width,
                linear.height,
                &linear.pixels,
                self.preview_linear_gen,
                self.exposure_ev,
                sg_id,
                dg_id,
                self.hdr_overlay_mode,
            )
        } else {
            linear.to_tonemapped_rgba8_gamuts(self.exposure_ev, self.scene_gamut, self.tonemap)
        };
        let n_pix = (linear.width * linear.height) as usize;

        // If a filmstrip frame is selected, highlight its exact stitched contribution region in warm amber
        if let Some(sel) = self.selected_frame
            && self.preview_label_grid.len() == n_pix
        {
            let target = sel as u16;
            let w = linear.width as usize;
            let h = linear.height as usize;
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let off = i * 4;
                    if self.preview_label_grid[i] == target {
                        let is_border = (x > 0 && self.preview_label_grid[i - 1] != target)
                            || (x + 1 < w && self.preview_label_grid[i + 1] != target)
                            || (y > 0 && self.preview_label_grid[i - w] != target)
                            || (y + 1 < h && self.preview_label_grid[i + w] != target);
                        if is_border {
                            rgba[off] = ACCENT_AMBER.r();
                            rgba[off + 1] = ACCENT_AMBER.g();
                            rgba[off + 2] = ACCENT_AMBER.b();
                        } else {
                            // Subtle warm tint on the active frame's stitched region
                            rgba[off] = ((rgba[off] as u16 * 85 + ACCENT_AMBER.r() as u16 * 15) / 100) as u8;
                            rgba[off + 1] = ((rgba[off + 1] as u16 * 85 + ACCENT_AMBER.g() as u16 * 15) / 100) as u8;
                            rgba[off + 2] = ((rgba[off + 2] as u16 * 85 + ACCENT_AMBER.b() as u16 * 15) / 100) as u8;
                        }
                    } else if self.preview_label_grid[i] != u16::MAX {
                        // Slightly dim non-selected frames so the selected frame's contribution pops clearly
                        rgba[off] = (rgba[off] as u16 * 55 / 100) as u8;
                        rgba[off + 1] = (rgba[off + 1] as u16 * 55 / 100) as u8;
                        rgba[off + 2] = (rgba[off + 2] as u16 * 55 / 100) as u8;
                    }
                }
            }
        }

        if self.show_seams && self.preview_seam_mask.len() == n_pix {
            for (i, &flag) in self.preview_seam_mask.iter().enumerate() {
                if flag != 0 {
                    let off = i * 4;
                    rgba[off] = ACCENT_CYAN.r();
                    rgba[off + 1] = ACCENT_CYAN.g();
                    rgba[off + 2] = ACCENT_CYAN.b();
                    rgba[off + 3] = 255;
                }
            }
        }
        // Overlay Red (Gen Fill Sample Source) & Green (Gen Fill Target) soft-hardness brush masks
        if self.genfill_sample_mask.len() == n_pix && self.genfill_target_mask.len() == n_pix {
            for i in 0..n_pix {
                let off = i * 4;
                let rs = self.genfill_sample_mask[i] as u32;
                let gs = self.genfill_target_mask[i] as u32;
                if rs > 0 {
                    let a = (rs * 48) / 255;
                    let inv = 100 - a;
                    rgba[off] = ((rgba[off] as u32 * inv + 235 * a) / 100) as u8;
                    rgba[off + 1] = ((rgba[off + 1] as u32 * inv + 45 * a) / 100) as u8;
                    rgba[off + 2] = ((rgba[off + 2] as u32 * inv + 55 * a) / 100) as u8;
                } else if gs > 0 {
                    let a = (gs * 48) / 255;
                    let inv = 100 - a;
                    rgba[off] = ((rgba[off] as u32 * inv + 40 * a) / 100) as u8;
                    rgba[off + 1] = ((rgba[off + 1] as u32 * inv + 225 * a) / 100) as u8;
                    rgba[off + 2] = ((rgba[off + 2] as u32 * inv + 95 * a) / 100) as u8;
                }
            }
        }
        // Optional Focus Depth Map overlay (color-codes each pixel's winning focus plane: Cyan Near -> Gold Mid -> Magenta Far)
        if self.show_focus_map
            && self.focus_depth_map.len() == n_pix
            && self.focus_frame_count >= 2
        {
            let denom = (self.focus_frame_count - 1) as f32;
            for (i, &plane_idx) in self.focus_depth_map.iter().enumerate() {
                let t = (plane_idx as f32 / denom).clamp(0.0, 1.0);
                // 4-stop perceptual depth ramp: Cyan -> Emerald -> Gold -> Magenta
                let (cr, cg, cb) = if t < 0.333 {
                    let u = t * 3.0;
                    (
                        0.0 + u * 34.0,
                        229.0 + u * (211.0 - 229.0),
                        255.0 + u * (130.0 - 255.0),
                    )
                } else if t < 0.666 {
                    let u = (t - 0.333) * 3.0;
                    (
                        34.0 + u * (250.0 - 34.0),
                        211.0 + u * (204.0 - 211.0),
                        130.0 + u * (21.0 - 130.0),
                    )
                } else {
                    let u = (t - 0.666) * 3.0;
                    (
                        250.0 + u * (232.0 - 250.0),
                        204.0 + u * (121.0 - 204.0),
                        21.0 + u * (249.0 - 21.0),
                    )
                };
                let off = i * 4;
                rgba[off] = ((rgba[off] as f32 * 0.38) + cr * 0.62) as u8;
                rgba[off + 1] = ((rgba[off + 1] as f32 * 0.38) + cg * 0.62) as u8;
                rgba[off + 2] = ((rgba[off + 2] as f32 * 0.38) + cb * 0.62) as u8;
            }
        }
        let cimg = ColorImage::from_rgba_unmultiplied(
            [linear.width as usize, linear.height as usize],
            &rgba,
        );
        self.preview_rgba8_cache = rgba;
        self.look360_dirty = true;
        self.lookdev_dirty = true;
        self.vfx_stage_dirty = true;
        self.preview_texture = Some(ctx.load_texture("rustorama_preview", cimg, TextureOptions::LINEAR));
    }

    /// Renders a live rectilinear 360° look-around view by ray-marching into the cached
    /// tone-mapped equirectangular preview buffer in parallel (Keystone-style spherical viewer).
    fn rebuild_look360_texture(&mut self, ctx: &egui::Context, out_w: usize, out_h: usize) {
        let Some(ref linear) = self.preview_linear else {
            return;
        };
        let src_w = linear.width as usize;
        let src_h = linear.height as usize;
        if src_w == 0 || src_h == 0 || self.preview_rgba8_cache.len() < src_w * src_h * 4 {
            return;
        }
        let out_w = out_w.clamp(320, 1280);
        let out_h = out_h.clamp(200, 760);

        let src = &self.preview_rgba8_cache;
        let hfov_src = (self.preview_effective_fov_deg[0] as f32).to_radians().max(0.05);
        let vfov_src = (self.preview_effective_fov_deg[1] as f32).to_radians().max(0.05);
        let wrap_x = self.preview_effective_fov_deg[0] >= 358.0;

        let t = (self.look360_fov_deg.to_radians() * 0.5).tan();
        let half_w = out_w as f32 * 0.5;
        let half_h = out_h as f32 * 0.5;
        let (cp, sp) = (self.look360_pitch.cos(), self.look360_pitch.sin());
        let (cy, sy) = (self.look360_yaw.cos(), self.look360_yaw.sin());

        let mut out = vec![0u8; out_w * out_h * 4];
        out.par_chunks_exact_mut(out_w * 4)
            .enumerate()
            .for_each(|(py, row)| {
                let dy = (py as f32 + 0.5 - half_h) / half_w;
                for px in 0..out_w {
                    let dx = (px as f32 + 0.5 - half_w) / half_w;
                    let rx0 = dx * t;
                    let ry0 = -dy * t;
                    let rz0 = 1.0_f32;
                    let inv_len = 1.0 / (rx0 * rx0 + ry0 * ry0 + rz0 * rz0).sqrt();
                    let rx = rx0 * inv_len;
                    let ry = ry0 * inv_len;
                    let rz = rz0 * inv_len;

                    // Pitch around X, then Yaw around Y
                    let ry1 = ry * cp + rz * sp;
                    let rz1 = -ry * sp + rz * cp;
                    let rx2 = rx * cy + rz1 * sy;
                    let rz2 = -rx * sy + rz1 * cy;

                    let lon = rx2.atan2(rz2); // [-PI, PI]
                    let lat = ry1.clamp(-1.0, 1.0).asin(); // [-PI/2, PI/2]

                    let u = 0.5 + lon / hfov_src;
                    let v = 0.5 - lat / vfov_src;

                    let dst_off = px * 4;
                    if v < 0.0 || v > 1.0 || (!wrap_x && (u < 0.0 || u > 1.0)) {
                        row[dst_off] = 10;
                        row[dst_off + 1] = 12;
                        row[dst_off + 2] = 16;
                        row[dst_off + 3] = 255;
                        continue;
                    }

                    let u_wrapped = if wrap_x { u.rem_euclid(1.0) } else { u };
                    let fx = u_wrapped * (src_w - 1) as f32;
                    let fy = v * (src_h - 1) as f32;
                    let x0 = (fx.floor() as usize).min(src_w - 1);
                    let y0 = (fy.floor() as usize).min(src_h - 1);
                    let x1 = if wrap_x { (x0 + 1) % src_w } else { (x0 + 1).min(src_w - 1) };
                    let y1 = (y0 + 1).min(src_h - 1);
                    let tx = fx - fx.floor();
                    let ty = fy - fy.floor();

                    let i00 = (y0 * src_w + x0) * 4;
                    let i10 = (y0 * src_w + x1) * 4;
                    let i01 = (y1 * src_w + x0) * 4;
                    let i11 = (y1 * src_w + x1) * 4;

                    let w00 = (1.0 - tx) * (1.0 - ty);
                    let w10 = tx * (1.0 - ty);
                    let w01 = (1.0 - tx) * ty;
                    let w11 = tx * ty;

                    for c in 0..3 {
                        let val = src[i00 + c] as f32 * w00
                            + src[i10 + c] as f32 * w10
                            + src[i01 + c] as f32 * w01
                            + src[i11 + c] as f32 * w11;
                        row[dst_off + c] = val.round().clamp(0.0, 255.0) as u8;
                    }
                    row[dst_off + 3] = 255;
                }
            });

        let cimg = ColorImage::from_rgba_unmultiplied([out_w, out_h], &out);
        self.look360_texture =
            Some(ctx.load_texture("rustorama_look360", cimg, TextureOptions::LINEAR));
        self.look360_dirty = false;
    }

    fn ui_top_bar(&mut self, ctx: &egui::Context) {
        let top_resp = egui::TopBottomPanel::top("rustorama_top_bar")
            .exact_height(50.0)
            .frame(
                Frame::new()
                    .fill(BG_OBSIDIAN)
                    .stroke(Stroke::new(1.0_f32, BORDER_SLATE))
                    .inner_margin(Margin::symmetric(14, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    // Left: 6-blade Aperture Logo + Futurama-style RUST'O'RAMA wordmark + Project Actions
                    draw_rustorama_logo(ui, 26.0);
                    draw_rustorama_wordmark(ui);
                    ui.add_space(6.0);
                    ui.label(RichText::new("|").color(BORDER_SLATE));
                    ui.add_space(4.0);
                    if ui
                        .button("Open Images")
                        .on_hover_text("Load DNG/RAW, JPEG, PNG, TIFF, EXR, or HDR frames and auto-align them into a panorama.")
                        .clicked()
                        && let Some(files) = rfd::FileDialog::new()
                            .set_title("Select Panorama / HDR / DNG RAW Images")
                            .add_filter("All Supported Images & RAW", IMAGE_EXTENSIONS)
                            .add_filter("DNG / Camera RAW", &["dng", "arw", "cr2", "cr3", "nef", "raf", "orf", "rw2", "pef", "srw"])
                            .add_filter("HDR / EXR", &["exr", "hdr"])
                            .add_filter("Standard & iPhone Images", &["jpg", "jpeg", "png", "tif", "tiff", "webp", "heic", "heif", "hif"])
                            .pick_files()
                    {
                        self.load_images(files, !self.focus_mode);
                    }
                    if ui
                        .button("Open Project")
                        .on_hover_text("Open a saved .rustorama or JSON stitch project.")
                        .clicked()
                        && let Some(file) = rfd::FileDialog::new()
                            .set_title("Open RustORamaGUI Project")
                            .add_filter("RustORama Project", &["rustorama", "json", "toml"])
                            .pick_file()
                    {
                        self.load_project(file);
                    }
                    if ui
                        .add_enabled(!self.frames.is_empty(), egui::Button::new("Save Project"))
                        .on_hover_text("Save poses, lens calibration, retouch edits, and control points as .rustorama or JSON.")
                        .clicked()
                        && let Some(p) = rfd::FileDialog::new()
                            .set_file_name("project.rustorama")
                            .add_filter("RustORama Project", &["rustorama", "json"])
                            .save_file()
                    {
                        let _ = self.worker.tx.send(WorkerCmd::SyncPostEdits {
                            edits: self.post_edits.clone(),
                        });
                        let _ = self.worker.tx.send(WorkerCmd::SaveProject { path: p });
                    }

                    // Right: Export CTA + Simple | VFX Mode Toggle (zero overlap with centered tabs!)
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let export_btn = egui::Button::new(
                            RichText::new("  Export EXR  ")
                                .size(13.0)
                                .strong()
                                .color(Color32::from_rgb(18, 20, 24)),
                        )
                        .fill(ACCENT_AMBER)
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(6));
                        if ui
                            .add_enabled(!self.busy && !self.frames.is_empty(), export_btn)
                            .on_hover_text("Export the stitched panorama using the formats & resolution configured on the Render tab.")
                            .clicked()
                        {
                            self.trigger_export();
                        }

                        ui.add_space(6.0);
                        Frame::new()
                            .fill(BG_CARD)
                            .stroke(Stroke::new(1.0_f32, BORDER_SLATE))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::symmetric(3, 2))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 2.0;
                                    // Right-to-left layout renders visually as: [ Simple | VFX | Focus ]
                                    let focus_accent = Color32::from_rgb(168, 85, 247);
                                    let focus_btn = egui::Button::new(
                                        RichText::new("Focus").size(11.5).strong().color(if self.focus_mode {
                                            Color32::WHITE
                                        } else {
                                            Color32::from_rgb(192, 132, 252)
                                        }),
                                    )
                                    .fill(if self.focus_mode { focus_accent } else { Color32::TRANSPARENT })
                                    .stroke(Stroke::NONE)
                                    .corner_radius(CornerRadius::same(4));
                                    if ui
                                        .add(focus_btn)
                                        .on_hover_text("Focus Mode: dedicated 32-bit Depth-of-Field Focus Stacking workspace (separate from panorama stitching).")
                                        .clicked()
                                    {
                                        self.focus_mode = true;
                                        self.vfx_mode = false;
                                        self.show_seams = false;
                                        self.look360_mode = false;
                                    }
                                    let vfx_btn = egui::Button::new(
                                        RichText::new("VFX").size(11.5).strong().color(if self.vfx_mode && !self.focus_mode {
                                            Color32::from_rgb(16, 20, 26)
                                        } else {
                                            ACCENT_CYAN
                                        }),
                                    )
                                    .fill(if self.vfx_mode && !self.focus_mode { ACCENT_CYAN } else { Color32::TRANSPARENT })
                                    .stroke(Stroke::NONE)
                                    .corner_radius(CornerRadius::same(4));
                                    if ui
                                        .add(vfx_btn)
                                        .on_hover_text("VFX Mode: unlocks the VFX Tab (3D PBR Model Viewer, Macbeth ColorChecker, Sun Reconstruction, Cinema Backplates & USD/Blender Rigs).")
                                        .clicked()
                                    {
                                        self.focus_mode = false;
                                        self.vfx_mode = true;
                                        self.show_focus_map = false;
                                        self.lookdev_dirty = true;
                                        self.vfx_stage_dirty = true;
                                    }
                                    let is_simple = !self.vfx_mode && !self.focus_mode;
                                    let simple_btn = egui::Button::new(
                                        RichText::new("Simple").size(11.5).color(if is_simple {
                                            Color32::WHITE
                                        } else {
                                            TEXT_MUTED
                                        }),
                                    )
                                    .fill(if is_simple { BG_ELEVATED } else { Color32::TRANSPARENT })
                                    .stroke(Stroke::NONE)
                                    .corner_radius(CornerRadius::same(4));
                                    if ui
                                        .add(simple_btn)
                                        .on_hover_text("Simple Mode: clean, uncluttered panorama & HDRI stitching interface.")
                                        .clicked()
                                    {
                                        self.focus_mode = false;
                                        self.vfx_mode = false;
                                        self.show_focus_map = false;
                                        if self.active_tab == WorkspaceTab::Vfx {
                                            self.active_tab = WorkspaceTab::Seams;
                                        }
                                    }
                                });
                            });
                    });
                });
            });

        // Truly horizontally centered Segmented Mode Tabs (Ingest | Align | Seams | Render)
        let top_rect = top_resp.response.rect;
        egui::Area::new(egui::Id::new("rustorama_centered_tabs"))
            .order(egui::Order::Foreground)
            .anchor(Align2::CENTER_TOP, Vec2::new(0.0, top_rect.min.y + 8.0))
            .show(ctx, |ui| {
                Frame::new()
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0_f32, BORDER_SLATE))
                    .corner_radius(CornerRadius::same(7))
                    .inner_margin(Margin::same(3))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            if self.focus_mode {
                                ui.label(
                                    RichText::new("Focus Stacking Studio · 32-Bit Linear Depth-of-Field")
                                        .size(12.5)
                                        .strong()
                                        .color(Color32::from_rgb(192, 132, 252)),
                                );
                            } else {
                            let tabs: &[WorkspaceTab] = if self.vfx_mode {
                                &WorkspaceTab::VFX_TABS
                            } else {
                                &WorkspaceTab::SIMPLE_TABS
                            };
                            for &tab in tabs {
                                let active = self.active_tab == tab;
                                let btn = egui::Button::new(
                                    RichText::new(tab.label()).size(12.5).color(if active {
                                        if tab == WorkspaceTab::Vfx { ACCENT_CYAN } else { Color32::WHITE }
                                    } else if tab == WorkspaceTab::Vfx {
                                        ACCENT_CYAN
                                    } else {
                                        TEXT_MUTED
                                    }),
                                )
                                .fill(if active {
                                    BG_ELEVATED
                                } else {
                                    Color32::TRANSPARENT
                                })
                                .stroke(if active {
                                    Stroke::new(1.0_f32, if tab == WorkspaceTab::Vfx { ACCENT_CYAN } else { BORDER_SLATE })
                                } else {
                                    Stroke::NONE
                                })
                                .corner_radius(CornerRadius::same(5));
                                let tab_tip = match tab {
                                    WorkspaceTab::Ingest => "Ingest: configure HDR bracketing, lens model, denoising, and frame inclusion.",
                                    WorkspaceTab::Align => "Align: auto-align poses, level the horizon, and inspect solved camera metrics.",
                                    WorkspaceTab::Seams => "Blend: adjust exposure/WB/vignetting blending, pyramid levels, and framing.",
                                    WorkspaceTab::Render => "Render: choose 16K/30K presets, Linear/sRGB gamut, and export formats.",
                                    WorkspaceTab::Vfx => "VFX: load & orbit 3D .OBJ/.GLB models lit by your 32-bit HDRI, Macbeth ColorChecker calibration, sun reconstruction, cinema backplates & USD/Blender rigs.",
                                };
                                if ui.add(btn).on_hover_text(tab_tip).clicked() {
                                    self.active_tab = tab;
                                    // Automatically turn off brush / Clone Stamp tools when leaving Blend (e.g. switching to Render)
                                    if tab != WorkspaceTab::Seams {
                                        self.brush_tool = ViewportBrushTool::None;
                                        self.marquee_start_uv = None;
                                        self.lasso_points_uv.clear();
                                    }
                                    match tab {
                                        WorkspaceTab::Seams => {
                                            self.show_seams = true;
                                            self.preview_dirty_tonemap = true;
                                        }
                                        WorkspaceTab::Align | WorkspaceTab::Render => {
                                            self.show_seams = false;
                                            self.preview_dirty_tonemap = true;
                                        }
                                        WorkspaceTab::Vfx => {
                                            self.vfx_stage_dirty = true;
                                        }
                                        WorkspaceTab::Ingest => {}
                                    }
                                }
                            }
                            }
                        });
                    });
            });
    }

    fn ui_focus_mode_inspector(&mut self, ui: &mut egui::Ui) {
        let focus_purple = Color32::from_rgb(192, 132, 252);
        Frame::new()
            .fill(Color32::from_rgb(24, 20, 36))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(65, 48, 102)))
            .corner_radius(CornerRadius::same(7))
            .inner_margin(Margin::symmetric(9, 7))
            .show(ui, |ui| {
                ui.label(
                    RichText::new("Focus Stacking Studio")
                        .size(12.0)
                        .strong()
                        .color(focus_purple),
                );
                ui.add_space(2.0);
                ui.label(
                    RichText::new("Load 2–N focus-bracketed macro or landscape shots, pick your fusion method, and merge front-to-back sharp detail in 32-bit linear float.")
                        .size(10.5)
                        .color(TEXT_MUTED),
                );
            });
        ui.add_space(8.0);

        // Card 1: Alignment & Fusion Engine
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Alignment & Fusion Engine").size(14.0).strong());
            ui.add_space(6.0);

            ui.horizontal(|ui| {
                ui.label(RichText::new("Merge Method").color(TEXT_MUTED))
                    .on_hover_text("Pyramid: crispest detail. Hybrid: Pyramid detail + Weighted smoothness. Weighted: lowest noise. Depth-Map: natural optical bokeh.");
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    egui::ComboBox::from_id_salt("focus_method_combo")
                        .selected_text(self.focus_opts.method.label())
                        .width(168.0)
                        .show_ui(ui, |ui| {
                            for m in stitch_io::focus_stack::FocusMergeMethod::ALL {
                                ui.selectable_value(&mut self.focus_opts.method, m, m.label());
                            }
                        });
                });
            });

            ui.checkbox(
                &mut self.focus_opts.align_focus_breathing,
                "Align Focus Breathing (Chained)",
            )
            .on_hover_text("Sequentially aligns adjacent focus planes to compensate for optical lens magnification shift (focus breathing) and tripod drift.");

            ui.horizontal(|ui| {
                ui.label(RichText::new("Consistency").color(TEXT_MUTED))
                    .on_hover_text("Spatial median filter passes on the depth map to remove isolated noise speckles in smooth bokeh.");
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    for (v, lbl) in [(2u8, "Strong"), (1, "Balanced"), (0, "Off")] {
                        ui.selectable_value(&mut self.focus_opts.consistency, v, lbl);
                    }
                });
            });

            ui.horizontal(|ui| {
                ui.label(RichText::new("Noise Floor").color(TEXT_MUTED))
                    .on_hover_text("Flat out-of-focus regions below this sharpness threshold blend smoothly instead of chasing sensor grain.");
                ui.add(
                    egui::Slider::new(&mut self.focus_opts.contrast_threshold, 0.0..=0.025)
                        .fixed_decimals(4),
                );
            });

            ui.add_space(6.0);
            if ui
                .add_enabled(
                    !self.busy && self.frames.len() >= 2,
                    egui::Button::new(
                        RichText::new(format!("Run Focus Stack ({} Frames)", self.frames.len()))
                            .size(13.0)
                            .strong()
                            .color(focus_purple),
                    )
                    .min_size(Vec2::new(ui.available_width(), 32.0)),
                )
                .on_hover_text("Align focus breathing and merge all loaded frames into a single 32-bit scene-linear focus-stacked image.")
                .clicked()
            {
                self.busy = true;
                self.progress = 0.05;
                self.last_error = None;
                self.status_msg = "Aligning focus breathing & fusing focus stack...".into();
                let _ = self.worker.tx.send(WorkerCmd::RunFocusStack {
                    opts: self.focus_opts.clone(),
                });
            }
        });

        ui.add_space(7.0);

        // Card 2: Depth Map & Alignment Telemetry
        if !self.focus_depth_map.is_empty() {
            card_frame().show(ui, |ui| {
                ui.label(RichText::new("Depth Map & Alignment QA").size(14.0).strong());
                ui.add_space(4.0);
                if ui
                    .checkbox(&mut self.show_focus_map, "Show Focus Depth Map")
                    .on_hover_text("Color-code which focus plane won at each pixel: Cyan = Near -> Gold = Mid -> Magenta = Far.")
                    .changed()
                {
                    self.preview_dirty_tonemap = true;
                }
                if self.show_focus_map {
                    ui.label(
                        RichText::new("Near (Cyan)  ·  Mid (Gold)  ·  Far (Magenta)")
                            .size(10.5)
                            .color(TEXT_MUTED),
                    );
                }
                if !self.focus_alignments.is_empty() {
                    ui.add_space(4.0);
                    ui.collapsing("Per-Frame Breathing & Confidence", |ui| {
                        for (i, &(sc, dx, dy)) in self.focus_alignments.iter().enumerate() {
                            let conf = self.focus_confidences.get(i).copied().unwrap_or(1.0);
                            let col = if conf >= 0.80 {
                                Color32::from_rgb(74, 222, 128)
                            } else if conf >= 0.50 {
                                ACCENT_AMBER
                            } else {
                                Color32::from_rgb(248, 113, 113)
                            };
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("#{:02}", i + 1))
                                        .monospace()
                                        .size(10.5)
                                        .color(TEXT_MUTED),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "{:+.2}%  ({:+.1},{:+.1}px)",
                                        (sc - 1.0) * 100.0,
                                        dx,
                                        dy
                                    ))
                                    .monospace()
                                    .size(10.5)
                                    .color(TEXT_PRIMARY),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(format!("{:.0}%", conf * 100.0))
                                            .monospace()
                                            .size(10.5)
                                            .color(col),
                                    );
                                });
                            });
                        }
                    });
                }
            });
            ui.add_space(7.0);
        }

        // Card 3: Quick Export Focus Stack
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Export Focus Stack").size(14.0).strong());
            ui.add_space(4.0);
            let can_export = !self.busy && self.preview_linear.is_some();
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(can_export, egui::Button::new("Save PNG"))
                    .on_hover_text("Export tone-mapped 8-bit sRGB PNG of the focus-stacked image.")
                    .clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .set_file_name("focus_stack.png")
                        .add_filter("PNG Image", &["png"])
                        .save_file()
                    && let Some(ref img) = self.preview_linear
                {
                    self.busy = true;
                    let _ = self.worker.tx.send(WorkerCmd::ExportFocusStack {
                        image: img.clone(),
                        path,
                        exposure_ev: self.exposure_ev,
                        is_exr: false,
                        is_tiff16: false,
                    });
                }
                if ui
                    .add_enabled(can_export, egui::Button::new("Save 16-bit TIFF"))
                    .on_hover_text("Export 16-bit TIFF of the focus-stacked image.")
                    .clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .set_file_name("focus_stack.tif")
                        .add_filter("16-bit TIFF", &["tif", "tiff"])
                        .save_file()
                    && let Some(ref img) = self.preview_linear
                {
                    self.busy = true;
                    let _ = self.worker.tx.send(WorkerCmd::ExportFocusStack {
                        image: img.clone(),
                        path,
                        exposure_ev: self.exposure_ev,
                        is_exr: false,
                        is_tiff16: true,
                    });
                }
                if ui
                    .add_enabled(can_export, egui::Button::new("Save 32f EXR"))
                    .on_hover_text("Export full 32-bit scene-linear OpenEXR of the focus-stacked image.")
                    .clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .set_file_name("focus_stack.exr")
                        .add_filter("OpenEXR 32-bit", &["exr"])
                        .save_file()
                    && let Some(ref img) = self.preview_linear
                {
                    self.busy = true;
                    let _ = self.worker.tx.send(WorkerCmd::ExportFocusStack {
                        image: img.clone(),
                        path,
                        exposure_ev: self.exposure_ev,
                        is_exr: true,
                        is_tiff16: false,
                    });
                }
            });
        });
    }

    fn ui_right_inspector(&mut self, ctx: &egui::Context) {
        egui::SidePanel::right("rustorama_inspector")
            .exact_width(315.0)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(BG_OBSIDIAN)
                    .stroke(Stroke::new(1.0_f32, BORDER_SLATE))
                    .inner_margin(Margin::same(10)),
            )
            .show(ctx, |ui| {
                ScrollArea::vertical().show(ui, |ui| {
                    if self.focus_mode {
                        self.ui_focus_mode_inspector(ui);
                        return;
                    }
                    // Contextual step guide explaining what the user can adjust on this tab
                    let (guide_title, guide_body) = match self.active_tab {
                        WorkspaceTab::Ingest => (
                            "Step 1 · Ingest",
                            "Set HDR bracketing before opening bracketed shots, pick your lens model, run RAW Sensor Denoise on noisy frames, or toggle individual frames on/off.",
                        ),
                        WorkspaceTab::Align => (
                            "Step 2 · Align",
                            "Auto-Align matches features, solves 3D camera rotations & lens distortion, and levels the horizon. Adjust Advanced Solver Options only if frames fail to connect.",
                        ),
                        WorkspaceTab::Seams => (
                            "Step 3 · Blend, Crop & Retouch",
                            "Tune exposure/WB/vignetting, adjust Crop & Canvas (Auto, Full, or Manual), paint Red/Green masks for Guided Gen Fill, or Clone Stamp out birds & blemishes.",
                        ),
                        WorkspaceTab::Render => (
                            "Step 4 · Render & Export",
                            "Pick a VFX HDRI or 360° Backplate preset, choose Linear (default) or sRGB gamut, select output formats, and export full-resolution GPU tiles up to 30K.",
                        ),
                        WorkspaceTab::Vfx => (
                            "Step 5 · VFX 3D Lookdev & Calibration",
                            "Load a textured .OBJ/.GLB 3D model to orbit under your live 32-bit HDRI, toggle 18% Gray / Chrome / Roughness / Metalness, calibrate with Macbeth ColorChecker, or export USD/Blender rigs.",
                        ),
                    };
                    Frame::new()
                        .fill(Color32::from_rgb(20, 25, 34))
                        .stroke(Stroke::new(1.0_f32, BORDER_SLATE))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(guide_title)
                                    .size(12.0)
                                    .strong()
                                    .color(ACCENT_CYAN),
                            );
                            ui.add_space(2.0);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(guide_body).size(11.5).color(TEXT_MUTED),
                                )
                                .wrap(),
                            );
                        });
                    ui.add_space(8.0);

                    // --------------------------------------------------------
                    // TAB 1: INGEST — Bracketing, Lens Model, Denoising & Frame Toggle
                    // --------------------------------------------------------
                    if self.active_tab == WorkspaceTab::Ingest {
                        card_frame().show(ui, |ui| {
                            ui.label(RichText::new("Ingest & HDR Bracketing").size(14.5).strong());
                            ui.add_space(6.0);

                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Brackets / View:").color(TEXT_MUTED))
                                    .on_hover_text("Number of consecutive exposure-bracketed shots per camera angle (1 = single shot, or any N >= 2 for HDR merge).");
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut self.brackets_per_view)
                                            .range(1..=15)
                                            .speed(0.1),
                                    )
                                    .on_hover_text("Set any bracket count from 1 (Single) up to 15 HDR exposures per camera angle.");
                                });
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Presets:").size(11.0).color(TEXT_MUTED));
                                for b in [1usize, 3, 5, 7, 9] {
                                    ui.selectable_value(
                                        &mut self.brackets_per_view,
                                        b,
                                        if b == 1 { "Single".into() } else { format!("{b}") },
                                    );
                                }
                            });

                            if self.brackets_per_view > 1 {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Merge Mode").color(TEXT_MUTED));
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        egui::ComboBox::from_id_salt("bracket_mode_combo")
                                            .selected_text(self.bracket_mode.label())
                                            .width(155.0)
                                            .show_ui(ui, |ui| {
                                                ui.selectable_value(
                                                    &mut self.bracket_mode,
                                                    BracketMode::HdrLinear,
                                                    BracketMode::HdrLinear.label(),
                                                );
                                                ui.selectable_value(
                                                    &mut self.bracket_mode,
                                                    BracketMode::ExposureFusion,
                                                    BracketMode::ExposureFusion.label(),
                                                );
                                                ui.selectable_value(
                                                    &mut self.bracket_mode,
                                                    BracketMode::FocusStack,
                                                    BracketMode::FocusStack.label(),
                                                );
                                            });
                                    });
                                });
                            }

                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Lens Model").color(TEXT_MUTED));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let prev = self.lens_projection;
                                    egui::ComboBox::from_id_salt("lens_proj_combo")
                                        .selected_text(lens_projection_label(self.lens_projection))
                                        .width(155.0)
                                        .show_ui(ui, |ui| {
                                            for lp in [
                                                LensProjection::Rectilinear,
                                                LensProjection::EquidistantFisheye,
                                                LensProjection::EquisolidFisheye,
                                                LensProjection::StereographicFisheye,
                                            ] {
                                                ui.selectable_value(
                                                    &mut self.lens_projection,
                                                    lp,
                                                    lens_projection_label(lp),
                                                );
                                            }
                                        });
                                    if self.lens_projection != prev {
                                        let _ = self.worker.tx.send(WorkerCmd::SetLensProjection {
                                            lens_projection: self.lens_projection,
                                        });
                                    }
                                });
                            });

                            ui.horizontal(|ui| {
                                ui.checkbox(&mut self.use_manual_focal, "Manual Focal (px)");
                                if self.use_manual_focal {
                                    ui.add(
                                        egui::DragValue::new(&mut self.manual_focal_px)
                                            .range(200.0..=50000.0)
                                            .speed(10.0),
                                    );
                                }
                            });
                            if ui
                                .add_enabled(
                                    !self.busy && self.frames.len() >= 2,
                                    egui::Button::new("Apply Lens & Re-Align")
                                        .min_size(Vec2::new(ui.available_width(), 26.0)),
                                )
                                .on_hover_text("Apply your selected Lens Model and focal length override, then recalculate alignment & preview.")
                                .clicked()
                            {
                                self.busy = true;
                                self.progress = 0.05;
                                self.last_error = None;
                                self.status_msg = "Re-aligning with updated lens model...".into();
                                let _ = self.worker.tx.send(WorkerCmd::ApplyLensAndRealign {
                                    lens_projection: self.lens_projection,
                                    focal_override: self
                                        .use_manual_focal
                                        .then_some(self.manual_focal_px),
                                    opts: AlignOptions {
                                        optimize_distortion: self.optimize_distortion,
                                        optimize_principal: self.optimize_principal,
                                        prune_threshold_px: self.prune_threshold_px,
                                        lowe_ratio: self.lowe_ratio,
                                    },
                                    exposure_comp: self.exposure_comp,
                                    preview_proj: self.projection,
                                    preview_fov: self.fov_deg,
                                    crop_fill_mode: self.crop_fill_mode,
                                    pyramid_levels: self.pyramid_levels,
                                    bright_start: self.bright_source_start,
                                });
                            }

                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Luma:").size(11.0).color(TEXT_MUTED))
                                    .on_hover_text("Luminance grain suppression (preserves fine cloud & horizon edges).");
                                ui.add(egui::Slider::new(&mut self.denoise_luma, 0.0..=2.5).fixed_decimals(2));
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Chroma:").size(11.0).color(TEXT_MUTED))
                                    .on_hover_text("Color noise suppression (kills high-ISO magenta/green shadow blotches).");
                                ui.add(egui::Slider::new(&mut self.denoise_chroma, 0.0..=2.5).fixed_decimals(2));
                            });
                            if ui
                                .add_enabled(
                                    !self.busy && !self.frames.is_empty(),
                                    egui::Button::new("RAW Denoise All Frames")
                                        .min_size(Vec2::new(ui.available_width(), 28.0)),
                                )
                                .on_hover_text("Run Photographic RAW Sensor Denoise (Anscombe VST + Luminance-Guided Bilateral Chroma & Luma in 32-bit linear HDR) on every source frame before stitching.")
                                .clicked()
                            {
                                self.busy = true;
                                self.progress = 0.02;
                                self.last_error = None;
                                self.status_msg = "Starting RAW sensor denoising...".into();
                                let _ = self.worker.tx.send(WorkerCmd::DenoiseSourceFrames {
                                    only_view: None,
                                    luma_strength: self.denoise_luma,
                                    chroma_strength: self.denoise_chroma,
                                    projection: self.projection,
                                    fov_deg: self.fov_deg,
                                    crop_fill_mode: self.crop_fill_mode,
                                    pyramid_levels: self.pyramid_levels,
                                    bright_start: self.bright_source_start,
                                    exposure_comp: self.exposure_comp,
                                });
                            }

                            if let Some(sel) = self.selected_frame
                                && let Some(frame) = self.frames.get_mut(sel)
                            {
                                ui.separator();
                                ui.label(
                                    RichText::new(format!(
                                        "Selected: {} ({}×{}, {} bracket{})",
                                        frame.label,
                                        frame.dims[0],
                                        frame.dims[1],
                                        frame.bracket_count,
                                        if frame.bracket_count == 1 { "" } else { "s" }
                                    ))
                                    .size(11.5)
                                    .color(ACCENT_CYAN),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "Pose: Y {:+.1}°  P {:+.1}°  R {:+.1}°",
                                        frame.ypr_deg[0], frame.ypr_deg[1], frame.ypr_deg[2]
                                    ))
                                    .monospace()
                                    .size(11.0)
                                    .color(TEXT_MUTED),
                                );
                                let mut en = frame.enabled;
                                if ui.checkbox(&mut en, "Include View in Stitch").changed() {
                                    frame.enabled = en;
                                    if !self.busy {
                                        self.busy = true;
                                        let _ = self.worker.tx.send(WorkerCmd::SetViewEnabled {
                                            view_idx: sel,
                                            enabled: en,
                                            preview_proj: self.projection,
                                            preview_fov: self.fov_deg,
                                            crop_fill_mode: self.crop_fill_mode,
                                            exposure_comp: self.exposure_comp,
                                            pyramid_levels: self.pyramid_levels,
                                            bright_start: self.bright_source_start,
                                        });
                                    }
                                }
                            }
                        });
                    }

                    // --------------------------------------------------------
                    // TAB 2: ALIGN — Bundle Adjustment & Horizon Leveling
                    // --------------------------------------------------------
                    if self.active_tab == WorkspaceTab::Align {
                    card_frame().show(ui, |ui| {
                        ui.label(RichText::new("Bundle Adjustment").size(14.5).strong());
                        ui.add_space(6.0);

                        let (rms_str, cp_str) = match &self.align_summary {
                            Some(s) => (
                                format!("{:.2} px", s.final_rms_px),
                                format!("{} Control Points", s.inlier_control_points),
                            ),
                            None => ("—".to_string(), "0 Control Points".to_string()),
                        };
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("RMS:").color(TEXT_MUTED));
                            ui.label(
                                RichText::new(rms_str)
                                    .monospace()
                                    .strong()
                                    .color(ACCENT_CYAN),
                            );
                        });
                        ui.label(RichText::new(cp_str).size(12.5).color(TEXT_PRIMARY));
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Focal:").color(TEXT_MUTED));
                            ui.label(
                                RichText::new(format!("{:.1} px", self.focal_px))
                                    .monospace()
                                    .color(TEXT_PRIMARY),
                            );
                        });
                        ui.label(
                            RichText::new(format!(
                                "Distortion (auto-solved): a {:+.4}  b {:+.4}  c {:+.4}",
                                self.radial_abc[0], self.radial_abc[1], self.radial_abc[2]
                            ))
                            .monospace()
                            .size(11.0)
                            .color(TEXT_MUTED),
                        )
                        .on_hover_text("Automatically calibrated Brown-Conrady radial distortion coefficients from Stage-2 bundle adjustment.");

                        ui.add_space(4.0);
                        ui.collapsing("Advanced Solver Options", |ui| {
                            ui.checkbox(
                                &mut self.optimize_distortion,
                                "Optimize Radial Distortion (a, b, c)",
                            )
                            .on_hover_text("Jointly solve Brown-Conrady radial lens distortion in Stage-2 bundle adjustment.");
                            ui.checkbox(&mut self.optimize_principal, "Optimize Principal Offset")
                                .on_hover_text("Allow the solver to shift optical center (cx, cy) for decentered lenses.");
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Outlier Prune:").size(12.0).color(TEXT_MUTED))
                                    .on_hover_text("Discard control points whose reprojection error exceeds this pixel threshold after Stage 1.");
                                ui.add(
                                    egui::DragValue::new(&mut self.prune_threshold_px)
                                        .range(1.0..=25.0)
                                        .speed(0.25)
                                        .suffix(" px"),
                                )
                                .on_hover_text("Default: 5.0 px. Higher values keep looser cloud/foliage matches.");
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Lowe Ratio:").size(12.0).color(TEXT_MUTED))
                                    .on_hover_text("Nearest-neighbor descriptor ratio for RootSIFT matching (default: 0.78).");
                                ui.add(
                                    egui::DragValue::new(&mut self.lowe_ratio)
                                        .range(0.55..=0.92)
                                        .speed(0.01),
                                )
                                .on_hover_text("Higher values (0.80–0.85) find more matches on soft clouds; lower values (0.65–0.75) are stricter.");
                            });
                            if ui
                                .small_button("Reset Solver Defaults")
                                .on_hover_text("Restore all Advanced Solver Options back to recommended defaults.")
                                .clicked()
                            {
                                self.optimize_distortion = true;
                                self.optimize_principal = false;
                                self.prune_threshold_px = 5.0;
                                self.lowe_ratio = 0.78;
                            }

                            ui.separator();
                            ui.label(
                                RichText::new("Manual Radial Distortion (a, b, c)")
                                    .size(11.5)
                                    .strong()
                                    .color(TEXT_MUTED),
                            );
                            let mut lens_changed = false;
                            for (idx, name) in ["a:", "b:", "c:"].iter().enumerate() {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!("{name} {:+.4}", self.radial_abc[idx]))
                                            .monospace()
                                            .size(11.5)
                                            .color(TEXT_MUTED),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        let r = ui.add(
                                            egui::Slider::new(&mut self.radial_abc[idx], -0.12..=0.12)
                                                .show_value(false),
                                        );
                                        if r.double_clicked() {
                                            self.radial_abc[idx] = self.solved_radial_abc[idx];
                                            lens_changed = true;
                                        } else if r.drag_stopped() {
                                            lens_changed = true;
                                        }
                                    });
                                });
                            }
                            ui.horizontal(|ui| {
                                if ui
                                    .small_button("Reset Solved")
                                    .on_hover_text("Restore a, b, c to the last bundle-adjusted values.")
                                    .clicked()
                                {
                                    self.radial_abc = self.solved_radial_abc;
                                    lens_changed = true;
                                }
                                if ui
                                    .small_button("Zero (0,0,0)")
                                    .on_hover_text("Clear radial distortion back to zero.")
                                    .clicked()
                                {
                                    self.radial_abc = [0.0; 3];
                                    lens_changed = true;
                                }
                            });
                            if lens_changed && !self.busy {
                                let _ = self.worker.tx.send(WorkerCmd::UpdateLensAndPreview {
                                    radial_abc: self.radial_abc,
                                    exposure_comp: self.exposure_comp,
                                    preview_proj: self.projection,
                                    preview_fov: self.fov_deg,
                                    crop_fill_mode: self.crop_fill_mode,
                                    pyramid_levels: self.pyramid_levels,
                                    bright_start: self.bright_source_start,
                                });
                                self.busy = true;
                            }
                        });

                        if !self.frames.is_empty() {
                            ui.add_space(4.0);
                            ui.collapsing("Camera Poses · Y/P/R (Advanced)", |ui| {
                                ui.label(
                                    RichText::new("Manually nudge any frame's Yaw, Pitch, or Roll (°) if a frame drifted.")
                                        .size(10.5)
                                        .color(TEXT_MUTED),
                                );
                                let mut pose_edit: Option<(usize, [f64; 3])> = None;
                                for (fi, f) in self.frames.iter_mut().enumerate() {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(&f.label[..f.label.len().min(8)])
                                                .monospace()
                                                .size(10.5)
                                                .color(TEXT_PRIMARY),
                                        );
                                        let cy = ui.add(
                                            egui::DragValue::new(&mut f.ypr_deg[0])
                                                .range(-180.0..=180.0)
                                                .speed(0.25)
                                                .prefix("Y")
                                                .suffix("°"),
                                        );
                                        let cp = ui.add(
                                            egui::DragValue::new(&mut f.ypr_deg[1])
                                                .range(-90.0..=90.0)
                                                .speed(0.25)
                                                .prefix("P")
                                                .suffix("°"),
                                        );
                                        let cr = ui.add(
                                            egui::DragValue::new(&mut f.ypr_deg[2])
                                                .range(-180.0..=180.0)
                                                .speed(0.25)
                                                .prefix("R")
                                                .suffix("°"),
                                        );
                                        if cy.drag_stopped() || cp.drag_stopped() || cr.drag_stopped() {
                                            pose_edit = Some((fi, f.ypr_deg));
                                        }
                                    });
                                }
                                if let Some((vi, ypr)) = pose_edit
                                    && !self.busy
                                {
                                    self.busy = true;
                                    let _ = self.worker.tx.send(WorkerCmd::UpdateViewPoseAndPreview {
                                        view_idx: vi,
                                        ypr_deg: ypr,
                                        exposure_comp: self.exposure_comp,
                                        preview_proj: self.projection,
                                        preview_fov: self.fov_deg,
                                        crop_fill_mode: self.crop_fill_mode,
                                        pyramid_levels: self.pyramid_levels,
                                        bright_start: self.bright_source_start,
                                    });
                                }
                            });
                        }

                        ui.add_space(6.0);
                        let align_btn = egui::Button::new(
                            RichText::new("Auto-Align & Optimize")
                                .size(13.0)
                                .strong()
                                .color(ACCENT_AMBER),
                        )
                        .fill(ACCENT_AMBER_DARK)
                        .stroke(Stroke::new(1.0_f32, ACCENT_AMBER))
                        .min_size(Vec2::new(ui.available_width(), 32.0));
                        if ui
                            .add_enabled(!self.busy && self.frames.len() >= 2, align_btn)
                            .on_hover_text("Detect 5-octave DoG/RootSIFT features, run spherical RANSAC, optimize poses & lens distortion, and level the horizon.")
                            .clicked()
                        {
                            self.trigger_align();
                        }
                        if ui
                            .add_enabled(
                                !self.busy && self.frames.len() >= 2,
                                egui::Button::new("Level Horizon (Flat 2:1)")
                                    .min_size(Vec2::new(ui.available_width(), 26.0)),
                            )
                            .on_hover_text("Solve exact tripod zenith via camera right-axis SVD and rotate the panorama so the horizon sits flat across the 2:1 centerline.")
                            .clicked()
                        {
                            self.busy = true;
                            self.progress = 0.2;
                            self.status_msg = "Leveling horizon plane...".into();
                            let _ = self.worker.tx.send(WorkerCmd::LevelHorizonAndPreview {
                                projection: self.projection,
                                fov_deg: self.fov_deg,
                                crop_fill_mode: self.crop_fill_mode,
                                pyramid_levels: self.pyramid_levels,
                                bright_start: self.bright_source_start,
                                exposure_comp: self.exposure_comp,
                            });
                        }

                        ui.add_space(6.0);
                        ui.separator();
                        ui.label(RichText::new("Horizon & Azimuth (Y/P/R)").size(12.5).strong());
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Yaw").size(11.0).color(TEXT_MUTED));
                            ui.add(egui::DragValue::new(&mut self.horizon_ypr_deg[0]).range(-180.0..=180.0).speed(0.5).suffix("°"));
                            ui.label(RichText::new("Pitch").size(11.0).color(TEXT_MUTED));
                            ui.add(egui::DragValue::new(&mut self.horizon_ypr_deg[1]).range(-90.0..=90.0).speed(0.2).suffix("°"));
                            ui.label(RichText::new("Roll").size(11.0).color(TEXT_MUTED));
                            ui.add(egui::DragValue::new(&mut self.horizon_ypr_deg[2]).range(-45.0..=45.0).speed(0.2).suffix("°"));
                        });
                        ui.horizontal(|ui| {
                            let ch_on = self.horizon_drag_mode;
                            if ui
                                .selectable_label(ch_on, if ch_on { "Crosshair: ON" } else { "Crosshair" })
                                .on_hover_text("Show horizon & center-meridian crosshair on the viewport to align the sun and level the horizon.")
                                .clicked()
                            {
                                self.horizon_drag_mode = !self.horizon_drag_mode;
                            }
                            if ui
                                .add_enabled(!self.busy && !self.frames.is_empty(), egui::Button::new("Apply Y/P/R"))
                                .on_hover_text("Rotate all camera poses in 3D spherical space by the specified Yaw (center sun), Pitch, and Roll.")
                                .clicked()
                            {
                                let [dy, dp, dr] = self.horizon_ypr_deg;
                                self.horizon_ypr_deg = [0.0; 3];
                                self.busy = true;
                                self.progress = 0.2;
                                self.status_msg = format!("Rotating panorama ({dy:+.1}°, {dp:+.1}°, {dr:+.1}°)...");
                                let _ = self.worker.tx.send(WorkerCmd::RotateAllViewsYpr {
                                    dyaw_deg: dy,
                                    dpitch_deg: dp,
                                    droll_deg: dr,
                                    projection: self.projection,
                                    fov_deg: self.fov_deg,
                                    crop_fill_mode: self.crop_fill_mode,
                                    pyramid_levels: self.pyramid_levels,
                                    bright_start: self.bright_source_start,
                                    exposure_comp: self.exposure_comp,
                                });
                            }
                        });

                        ui.add_space(4.0);
                        if ui
                            .add_enabled(
                                !self.busy && self.frames.len() >= 2,
                                egui::Button::new("Manual Tie-Point Editor...")
                                    .min_size(Vec2::new(ui.available_width(), 26.0)),
                            )
                            .on_hover_text("Open side-by-side frame pair editor to click manual control points and rescue low-texture sky frames.")
                            .clicked()
                        {
                            let va = self.cp_view_a.min(self.frames.len().saturating_sub(1));
                            let vb = self.cp_view_b.min(self.frames.len().saturating_sub(1));
                            let vb = if vb == va { (va + 1) % self.frames.len() } else { vb };
                            self.cp_view_a = va;
                            self.cp_view_b = vb;
                            let _ = self.worker.tx.send(WorkerCmd::LoadControlPointPair {
                                view_a: va,
                                view_b: vb,
                            });
                        }
                    });
                    }

                    // --------------------------------------------------------
                    // TAB 3: SEAMS — Photometric Calibration & Blending
                    // --------------------------------------------------------
                    if self.active_tab == WorkspaceTab::Seams {
                    card_frame().show(ui, |ui| {
                        ui.label(RichText::new("Photometric & Blending").size(14.5).strong());
                        ui.add_space(6.0);

                        let mut needs_seam_refresh = false;
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Exposure Compensation").color(TEXT_MUTED))
                                .on_hover_text("Match exposure brightness smoothly across overlapping frames in linear light.");
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if toggle_switch(ui, &mut self.exposure_comp)
                                    .on_hover_text("Match exposure brightness across overlapping frames.")
                                    .changed()
                                {
                                    needs_seam_refresh = true;
                                }
                            });
                        });

                        ui.collapsing("White Balance & Vignetting", |ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Per-Channel White Balance").color(TEXT_MUTED))
                                    .on_hover_text("Equalize slight R/G/B color temperature shifts between frames.");
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if toggle_switch(ui, &mut self.wb_comp).changed() {
                                        needs_seam_refresh = true;
                                    }
                                });
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Radial Vignetting Fix").color(TEXT_MUTED))
                                    .on_hover_text("Compensate lens corner darkening before blending seams.");
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if toggle_switch(ui, &mut self.vignetting_comp).changed() {
                                        needs_seam_refresh = true;
                                    }
                                });
                            });
                        });

                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Laplacian Pyramid Levels").color(TEXT_MUTED))
                                .on_hover_text("Number of multi-band GPU pyramid levels (2–7). Higher values create wider, smoother sky/gradient transitions across seams.");
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.small_button("+").on_hover_text("More pyramid levels (smoother wide blends)").clicked() && self.pyramid_levels < 7 {
                                    self.pyramid_levels += 1;
                                }
                                ui.label(
                                    RichText::new(format!("{}", self.pyramid_levels))
                                        .monospace()
                                        .strong(),
                                );
                                if ui.small_button("-").on_hover_text("Fewer pyramid levels (tighter seam blend)").clicked() && self.pyramid_levels > 2 {
                                    self.pyramid_levels -= 1;
                                }
                            });
                        });

                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Bright-Source Pinning").color(TEXT_MUTED))
                                .on_hover_text("Linear luminance threshold above which extreme HDR light sources (e.g. the sun) are pinned to a single frame to prevent ringing halos.");
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.add(
                                    egui::DragValue::new(&mut self.bright_source_start)
                                        .range(2.0..=128.0)
                                        .speed(0.5)
                                        .suffix(" lin"),
                                )
                                .on_hover_text("Scene-linear luminance threshold for HDR sun-disk pinning (default: 16.0 lin).");
                            });
                        });

                        ui.add_space(4.0);
                        if ui
                            .add_enabled(
                                !self.busy && !self.frames.is_empty(),
                                egui::Button::new("Update GPU Preview")
                                    .min_size(Vec2::new(ui.available_width(), 28.0)),
                            )
                            .on_hover_text("Re-render the live GPU viewport preview with your current blending & pyramid settings.")
                            .clicked()
                            || needs_seam_refresh
                        {
                            self.trigger_preview_ex(needs_seam_refresh, needs_seam_refresh, None);
                        }
                    });

                    ui.add_space(7.0);

                    // CARD 2: Crop & Canvas (separated from Generative Fill!)
                    card_frame().show(ui, |ui| {
                        ui.label(RichText::new("Crop & Canvas").size(14.0).strong());
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Crop Mode").color(TEXT_MUTED))
                                .on_hover_text("Auto-Crop tightens to covered angles; Full 2:1 Canvas keeps exact 360°×180°; Manual Canvas lets you set custom FoV / canvas dimensions.");
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let prev_cf = self.crop_fill_mode;
                                egui::ComboBox::from_id_salt("crop_mode_combo")
                                    .selected_text(self.crop_fill_mode.label())
                                    .width(142.0)
                                    .show_ui(ui, |ui| {
                                        for m in CropFillMode::ALL {
                                            ui.selectable_value(&mut self.crop_fill_mode, m, m.label());
                                        }
                                    });
                                if self.crop_fill_mode != prev_cf {
                                    self.trigger_preview(false);
                                }
                            });
                        });
                        if self.crop_fill_mode == CropFillMode::Manual {
                            ui.label(
                                RichText::new("Drag the amber corner handles on the canvas to resize your crop live, then click Apply Crop (or press Enter).")
                                    .size(10.5)
                                    .color(TEXT_MUTED),
                            );
                            if let Some(ref lin) = self.preview_linear {
                                let [l, t, r, b] = self.manual_crop_uv;
                                let cw = ((r - l) * lin.width as f32).round().max(1.0) as u32;
                                let ch = ((b - t) * lin.height as f32).round().max(1.0) as u32;
                                ui.label(
                                    RichText::new(format!("Crop Box: {cw} × {ch} px"))
                                        .monospace()
                                        .size(11.5)
                                        .color(ACCENT_CYAN),
                                );
                            }
                            ui.horizontal(|ui| {
                                if ui
                                    .add_enabled(self.preview_linear.is_some(), egui::Button::new("Apply Crop"))
                                    .on_hover_text("Crop the panorama canvas immediately to the amber crop box (undoable with Ctrl+Z).")
                                    .clicked()
                                {
                                    self.apply_manual_crop_now();
                                }
                                if ui
                                    .small_button("Reset Box")
                                    .on_hover_text("Reset crop handles back to full canvas.")
                                    .clicked()
                                {
                                    self.manual_crop_uv = [0.0, 0.0, 1.0, 1.0];
                                }
                            });
                        }
                    });

                    ui.add_space(7.0);

                    // CARD 3: Brush-Guided Generative Fill (Red = Sample, Green = Fill)
                    card_frame().show(ui, |ui| {
                        ui.label(RichText::new("Generative Fill (PatchMatch)").size(14.0).strong());
                        ui.label(
                            RichText::new("Left-drag paints · Right-drag erases · Middle-drag pans · Ctrl+Z undoes.")
                                .size(10.5)
                                .color(TEXT_MUTED),
                        );
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut self.brush_tool, ViewportBrushTool::None, "Pan")
                                .on_hover_text("Normal viewport pan/click mode.");
                            let red_btn = ui.selectable_value(
                                &mut self.brush_tool,
                                ViewportBrushTool::GenFillSample,
                                RichText::new("Sample (Red)").color(Color32::from_rgb(248, 113, 113)),
                            );
                            red_btn.on_hover_text("Paint RED over texture to sample from (e.g. grass only, or sky only). Right-drag to erase.");
                            let grn_btn = ui.selectable_value(
                                &mut self.brush_tool,
                                ViewportBrushTool::GenFillTarget,
                                RichText::new("Fill (Green)").color(Color32::from_rgb(74, 222, 128)),
                            );
                            grn_btn.on_hover_text("Paint GREEN over missing black areas or jagged edges to fill. Right-drag to erase.");
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Shape:").size(11.5).color(TEXT_MUTED));
                            ui.selectable_value(&mut self.mask_shape, MaskShapeTool::Brush, "Brush");
                            ui.selectable_value(&mut self.mask_shape, MaskShapeTool::Rect, "Rect");
                            ui.selectable_value(&mut self.mask_shape, MaskShapeTool::Circle, "Circle");
                            ui.selectable_value(&mut self.mask_shape, MaskShapeTool::Lasso, "Lasso");
                        });
                        if self.mask_shape == MaskShapeTool::Brush {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Size:").size(11.5).color(TEXT_MUTED));
                                ui.add(egui::Slider::new(&mut self.brush_radius_px, 6.0..=150.0).suffix(" px"));
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Hardness:").size(11.5).color(TEXT_MUTED))
                                    .on_hover_text("100% = crisp brush edge; 0% = soft feathered edge.");
                                ui.add(egui::Slider::new(&mut self.brush_hardness, 0.0..=1.0));
                            });
                        }
                        ui.horizontal(|ui| {
                            if ui
                                .add_enabled(
                                    !self.busy && self.preview_linear.is_some(),
                                    egui::Button::new("Apply Gen Fill"),
                                )
                                .on_hover_text("Run Multi-Scale Coarse-to-Fine PatchMatch Content-Aware Fill in the background, sampling strictly from the red mask into the green mask.")
                                .clicked()
                                && let Some(lin_clone) = self.preview_linear.clone()
                            {
                                self.push_undo(true);
                                let wrap_x = self.projection == OutputProjection::Equirectangular;
                                self.post_edits.genfill_ops.push(stitch_core::model::GenFillOp {
                                    mask_width: lin_clone.width,
                                    mask_height: lin_clone.height,
                                    sample_mask: self.genfill_sample_mask.clone(),
                                    fill_mask: self.genfill_target_mask.clone(),
                                    wrap_x,
                                });
                                self.busy = true;
                                self.progress = 0.04;
                                self.last_error = None;
                                self.status_msg = "Starting Multi-Scale PatchMatch Gen Fill...".into();
                                let _ = self.worker.tx.send(WorkerCmd::ApplyGuidedGenFill {
                                    image: lin_clone,
                                    sample_mask: self.genfill_sample_mask.clone(),
                                    fill_mask: self.genfill_target_mask.clone(),
                                    wrap_x,
                                });
                            }
                            if ui
                                .small_button("Clear")
                                .on_hover_text("Clear red & green brush masks.")
                                .clicked()
                            {
                                self.push_undo(false);
                                self.genfill_sample_mask.fill(0);
                                self.genfill_target_mask.fill(0);
                                self.preview_dirty_tonemap = true;
                            }
                            if ui
                                .add_enabled(!self.undo_stack.is_empty(), egui::Button::new("Undo"))
                                .on_hover_text("Undo last brush, marquee, Gen Fill, or Clone Stamp edit (Ctrl+Z).")
                                .clicked()
                            {
                                self.pop_undo();
                            }
                        });
                    });

                    ui.add_space(7.0);

                    // CARD 4: Clone Stamp Retouch (remove birds, dust, seam blemishes)
                    card_frame().show(ui, |ui| {
                        ui.label(RichText::new("Clone Stamp Retouch").size(14.0).strong());
                        ui.label(
                            RichText::new("Alt + Click sets source · Drag paints · Middle-drag pans · Ctrl+Z undoes.")
                                .size(10.5)
                                .color(TEXT_MUTED),
                        );
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            let active = self.brush_tool == ViewportBrushTool::CloneStamp;
                            if ui
                                .selectable_label(active, if active { "Clone Stamp: ON" } else { "Clone Stamp: OFF" })
                                .on_hover_text("Toggle Clone Stamp tool (Alt+Click sets source crosshair, drag paints in 32-bit linear light).")
                                .clicked()
                            {
                                self.brush_tool = if active {
                                    ViewportBrushTool::None
                                } else {
                                    ViewportBrushTool::CloneStamp
                                };
                                self.clone_stroke_offset_uv = None;
                            }
                            if ui
                                .add_enabled(!self.undo_stack.is_empty(), egui::Button::new("Undo"))
                                .on_hover_text("Undo last Clone Stamp or brush edit (Ctrl+Z).")
                                .clicked()
                            {
                                self.pop_undo();
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Size:").size(11.5).color(TEXT_MUTED));
                            ui.add(egui::Slider::new(&mut self.brush_radius_px, 6.0..=150.0).suffix(" px"));
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Feather:").size(11.5).color(TEXT_MUTED));
                            ui.add(egui::Slider::new(&mut self.clone_feather, 0.1..=0.9));
                        });
                    });

                    ui.add_space(7.0);

                    // CARD 5: Nadir / Zenith Rectilinear Tripod Patcher
                    card_frame().show(ui, |ui| {
                        ui.label(RichText::new("Nadir / Zenith Patcher").size(14.0).strong());
                        ui.label(
                            RichText::new("Extract a distortion-free flat rectilinear view of the tripod (Nadir) or sky pole (Zenith), Clone Stamp it cleanly, and re-inject into the 360° sphere.")
                                .size(10.5)
                                .color(TEXT_MUTED),
                        );
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            if ui
                                .add_enabled(self.preview_linear.is_some(), egui::Button::new("Edit Nadir (Tripod)"))
                                .on_hover_text("Extract downward-looking rectilinear patch (110° FoV) for clean tripod removal.")
                                .clicked()
                                && let Some(ref lin) = self.preview_linear
                            {
                                self.pole_is_zenith = false;
                                self.pole_patch_linear = Some(stitch_engine::extract_pole_patch(lin, false, 1024, 110.0));
                                self.pole_patch_dirty = true;
                                self.pole_clone_src = None;
                                self.pole_clone_off = None;
                                self.pole_patch_open = true;
                            }
                            if ui
                                .add_enabled(self.preview_linear.is_some(), egui::Button::new("Edit Zenith (Sky)"))
                                .on_hover_text("Extract upward-looking rectilinear patch (110° FoV) for clean zenith sky patching.")
                                .clicked()
                                && let Some(ref lin) = self.preview_linear
                            {
                                self.pole_is_zenith = true;
                                self.pole_patch_linear = Some(stitch_engine::extract_pole_patch(lin, true, 1024, 110.0));
                                self.pole_patch_dirty = true;
                                self.pole_clone_src = None;
                                self.pole_clone_off = None;
                                self.pole_patch_open = true;
                            }
                        });
                    });

                    self.ui_vfx_sun_card(ui);
                    }

                    // --------------------------------------------------------
                    // TAB 4: RENDER — GPU Tile Output, Gamut & Delivery Presets
                    // --------------------------------------------------------
                    if self.active_tab == WorkspaceTab::Render {
                    card_frame().show(ui, |ui| {
                        ui.label(RichText::new("GPU Tile Output").size(14.5).strong());
                        ui.add_space(4.0);

                        // One-click VFX HDRI & 360° Backplate presets
                        ui.horizontal(|ui| {
                            if ui
                                .small_button("16K VFX HDRI")
                                .on_hover_text("Configure 16384×8192 2:1 Equirectangular, Linear gamut, 32-bit EXR + HDR.")
                                .clicked()
                            {
                                self.projection = OutputProjection::Equirectangular;
                                self.fov_deg = [360.0, 180.0];
                                self.crop_fill_mode = CropFillMode::FullCanvas;
                                self.output_res_idx = 3; // 16384x8192
                                self.output_gamut = OutputGamut::Linear;
                                self.export_exr = true;
                                self.export_hdr = true;
                                self.export_tiff16 = false;
                                self.export_png = true;
                                self.trigger_preview(false);
                            }
                            if ui
                                .small_button("30K 360° Backplate")
                                .on_hover_text("Configure 30000×15000 2:1 Equirectangular, 16-bit TIFF + PNG.")
                                .clicked()
                            {
                                self.projection = OutputProjection::Equirectangular;
                                self.fov_deg = [360.0, 180.0];
                                self.crop_fill_mode = CropFillMode::FullCanvas;
                                self.output_res_idx = 4; // 30000x15000
                                self.export_exr = false;
                                self.export_tiff16 = true;
                                self.export_png = true;
                                self.trigger_preview(false);
                            }
                        });
                        ui.add_space(4.0);

                        ui.horizontal(|ui| {
                            egui::ComboBox::from_id_salt("res_preset")
                                .selected_text(
                                    RichText::new(RES_PRESETS[self.output_res_idx].1)
                                        .monospace()
                                        .color(ACCENT_CYAN),
                                )
                                .width(220.0)
                                .show_ui(ui, |ui| {
                                    for (idx, (_, lbl)) in RES_PRESETS.iter().enumerate() {
                                        ui.selectable_value(&mut self.output_res_idx, idx, *lbl);
                                    }
                                });
                        });

                        if RES_PRESETS[self.output_res_idx].0[0] == 0 {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Size:").color(TEXT_MUTED));
                                ui.add(
                                    egui::DragValue::new(&mut self.custom_width)
                                        .range(512..=32768)
                                        .speed(64),
                                );
                                ui.label("×");
                                ui.add(
                                    egui::DragValue::new(&mut self.custom_height)
                                        .range(256..=16384)
                                        .speed(64),
                                );
                            });
                        }

                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Output Gamut").color(TEXT_MUTED))
                                .on_hover_text("Linear (default): scene-referred gamma 1.0 for VFX/3D lighting & linear compositing.\nsRGB: display-referred ACES tone-mapped sRGB for 16-bit TIFF/retouching.");
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                egui::ComboBox::from_id_salt("output_gamut_combo")
                                    .selected_text(self.output_gamut.label())
                                    .width(155.0)
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(
                                            &mut self.output_gamut,
                                            OutputGamut::Linear,
                                            OutputGamut::Linear.label(),
                                        );
                                        ui.selectable_value(
                                            &mut self.output_gamut,
                                            OutputGamut::Srgb,
                                            OutputGamut::Srgb.label(),
                                        );
                                    });
                            });
                        });

                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Tile Size:").color(TEXT_MUTED))
                                .on_hover_text("GPU tile size for out-of-core gigapixel rendering (1024px recommended).");
                            for sz in [512u32, 1024, 2048] {
                                ui.selectable_value(&mut self.tile_size, sz, format!("{sz}px"));
                            }
                        });

                        egui::Grid::new("export_fmt_grid")
                            .num_columns(3)
                            .spacing([10.0, 4.0])
                            .show(ui, |ui| {
                                ui.checkbox(&mut self.export_exr, "EXR 32f")
                                    .on_hover_text("32-bit float scene-linear OpenEXR (VFX / Blender / Unreal / Nuke HDRI standard).");
                                ui.checkbox(&mut self.export_hdr, "HDR")
                                    .on_hover_text("Radiance RGBE (.hdr) high dynamic range environment map.");
                                ui.checkbox(&mut self.export_tiff16, "TIFF 16")
                                    .on_hover_text("16-bit per channel TIFF (Linear or sRGB based on Output Gamut above).");
                                ui.end_row();
                                ui.checkbox(&mut self.export_psd, "PSD")
                                    .on_hover_text("Layered Photoshop .psd with individual warped frames + blended composite.");
                                ui.checkbox(&mut self.export_png, "PNG")
                                    .on_hover_text("8-bit ACES Filmic tone-mapped sRGB PNG preview.");
                                ui.checkbox(&mut self.export_web, "360° Web")
                                    .on_hover_text("Standalone HTML5 WebGL interactive 360° viewer page.");
                                ui.end_row();
                            });

                        ui.add_space(6.0);
                        if ui
                            .add_enabled(
                                !self.busy && !self.frames.is_empty(),
                                egui::Button::new("Render Final Preview (8K)")
                                    .min_size(Vec2::new(ui.available_width(), 28.0)),
                            )
                            .on_hover_text("Render a full-quality 8K GPU preview with all current photometric & blending settings before exporting.")
                            .clicked()
                        {
                            self.trigger_preview_ex(true, false, Some(8192));
                        }
                        let export_cta = egui::Button::new(
                            RichText::new("Export Panorama")
                                .size(13.0)
                                .strong()
                                .color(Color32::from_rgb(18, 20, 24)),
                        )
                        .fill(ACCENT_AMBER)
                        .min_size(Vec2::new(ui.available_width(), 32.0));
                        if ui
                            .add_enabled(!self.busy && !self.frames.is_empty(), export_cta)
                            .clicked()
                        {
                            self.trigger_export();
                        }
                    });

                    ui.add_space(7.0);

                    // CARD 2: Batch Folder Queue (stitch multiple shoots unattended)
                    card_frame().show(ui, |ui| {
                        ui.label(RichText::new("Batch Folder Queue").size(14.0).strong());
                        ui.label(
                            RichText::new("Queue multiple source image folders to auto-align, stitch, and export using the settings above.")
                                .size(10.5)
                                .color(TEXT_MUTED),
                        );
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            if ui
                                .button("+ Add Folder...")
                                .on_hover_text("Pick a folder of RAW/DNG/JPEG panorama frames to add to the batch queue.")
                                .clicked()
                                && let Some(dir) = rfd::FileDialog::new()
                                    .set_title("Select Panorama Folder for Batch Queue")
                                    .pick_folder()
                            {
                                if !self.batch_folders.contains(&dir) {
                                    self.batch_folders.push(dir);
                                }
                            }
                            if ui
                                .add_enabled(!self.batch_folders.is_empty(), egui::Button::new("Clear"))
                                .clicked()
                            {
                                self.batch_folders.clear();
                            }
                        });
                        if !self.batch_folders.is_empty() {
                            let mut remove_idx = None;
                            for (bi, dir) in self.batch_folders.iter().enumerate() {
                                ui.horizontal(|ui| {
                                    let short = dir
                                        .file_name()
                                        .and_then(|n| n.to_str())
                                        .unwrap_or("folder");
                                    ui.label(RichText::new(format!("{}. {short}", bi + 1)).size(11.0).color(TEXT_PRIMARY));
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if ui.small_button("×").clicked() {
                                            remove_idx = Some(bi);
                                        }
                                    });
                                });
                            }
                            if let Some(ri) = remove_idx {
                                self.batch_folders.remove(ri);
                            }
                            ui.add_space(4.0);
                            if ui
                                .add_enabled(
                                    !self.busy,
                                    egui::Button::new(format!("Run Batch ({} folders)", self.batch_folders.len()))
                                        .min_size(Vec2::new(ui.available_width(), 28.0)),
                                )
                                .clicked()
                            {
                                let [w, h] = self.resolved_output_dims();
                                self.busy = true;
                                self.progress = 0.01;
                                self.status_msg = "Starting batch stitch queue...".into();
                                let _ = self.worker.tx.send(WorkerCmd::RunBatchQueue {
                                    folders: self.batch_folders.clone(),
                                    brackets_per_view: self.brackets_per_view,
                                    bracket_mode: self.bracket_mode,
                                    lens_projection: self.lens_projection,
                                    render_opts: RenderOptions {
                                        width: w,
                                        height: h,
                                        projection: self.projection,
                                        fov_deg: self.fov_deg,
                                        tile_size: self.tile_size,
                                        pyramid_levels: self.pyramid_levels,
                                        bright_source_start: self.bright_source_start,
                                        bright_source_full: self.bright_source_start * 4.0,
                                        crop_valid: self.crop_fill_mode == CropFillMode::AutoCrop,
                                        crop_fill_mode: self.crop_fill_mode,
                                    },
                                    export_exr: self.export_exr,
                                    export_tiff16: self.export_tiff16,
                                    export_png: self.export_png,
                                    output_srgb: self.output_gamut == OutputGamut::Srgb,
                                    exposure_ev: self.exposure_ev,
                                });
                            }
                        }
                    });

                    self.ui_vfx_render_cards(ui);
                    }

                    // --------------------------------------------------------
                    // TAB 5: VFX — 3D PBR Stage, Macbeth CCM, Sun & Rig Export
                    // --------------------------------------------------------
                    if self.active_tab == WorkspaceTab::Vfx && self.vfx_mode {
                        self.ui_vfx_tab_inspector(ui);
                    }

                    // Always show status & any warnings/errors clearly on every tab
                    ui.add_space(8.0);
                    ui.add(
                        egui::Label::new(
                            RichText::new(&self.status_msg)
                                .size(11.5)
                                .color(TEXT_MUTED),
                        )
                        .wrap(),
                    );

                    if let Some(ref err) = self.last_error {
                        ui.add_space(6.0);
                        Frame::new()
                            .fill(Color32::from_rgb(48, 20, 24))
                            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(185, 58, 68)))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::same(8))
                            .show(ui, |ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(err)
                                            .size(11.5)
                                            .color(Color32::from_rgb(252, 165, 165)),
                                    )
                                    .wrap(),
                                );
                            });
                    }
                });
            });
    }

    fn ui_bottom_filmstrip(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("rustorama_filmstrip")
            .exact_height(186.0)
            .frame(
                Frame::new()
                    .fill(BG_OBSIDIAN)
                    .stroke(Stroke::new(1.0_f32, BORDER_SLATE))
                    .inner_margin(Margin::symmetric(14, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let focal_str = self
                        .frames
                        .first()
                        .and_then(|f| f.focal_mm)
                        .map(|m| format!(" · {:.0}mm", m))
                        .unwrap_or_default();
                    let status_tag = if self.align_summary.is_some() {
                        " · Aligned"
                    } else {
                        ""
                    };
                    ui.label(
                        RichText::new(format!(
                            "SOURCE FRAMES ({}){focal_str}{status_tag}",
                            self.frames.len()
                        ))
                        .size(11.5)
                        .strong()
                        .color(TEXT_MUTED),
                    );
                });

                ui.add_space(4.0);
                ScrollArea::horizontal().show(ui, |ui| {
                    ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 10.0;
                        for (i, frame) in self.frames.iter().enumerate() {
                            let selected = self.selected_frame == Some(i);
                            let mut clicked_card = false;
                            let mut dbl_clicked_card = false;
                            let card_resp = Frame::new()
                                .fill(BG_CARD)
                                .stroke(Stroke::new(
                                    if selected { 1.5_f32 } else { 1.0_f32 },
                                    if selected { ACCENT_AMBER } else { BORDER_SLATE },
                                ))
                                .corner_radius(CornerRadius::same(7))
                                .inner_margin(Margin::same(5))
                                .show(ui, |ui| {
                                    ui.set_width(136.0);
                                    ui.vertical(|ui| {
                                        let (thumb_rect, thumb_resp) = ui.allocate_exact_size(
                                            Vec2::new(126.0, 68.0),
                                            Sense::click(),
                                        );
                                        let thumb_resp = thumb_resp.on_hover_text(format!(
                                            "{}\nClick: highlight contribution in stitched panorama\nDouble-click: open Full-Res Inspector",
                                            frame.label
                                        ));
                                        if thumb_resp.double_clicked() {
                                            dbl_clicked_card = true;
                                        } else if thumb_resp.clicked() {
                                            clicked_card = true;
                                        }
                                        if let Some(tex) = self.thumb_textures.get(i) {
                                            ui.painter().image(
                                                tex.id(),
                                                thumb_rect,
                                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                                if frame.enabled {
                                                    Color32::WHITE
                                                } else {
                                                    Color32::from_gray(90)
                                                },
                                            );
                                        }
                                        if let Some(fmm) = frame.focal_mm {
                                            let badge = Rect::from_min_size(
                                                thumb_rect.min + Vec2::new(4.0, 4.0),
                                                Vec2::new(36.0, 16.0),
                                            );
                                            ui.painter().rect_filled(
                                                badge,
                                                CornerRadius::same(4),
                                                Color32::from_rgba_unmultiplied(12, 14, 18, 200),
                                            );
                                            ui.painter().text(
                                                badge.center(),
                                                Align2::CENTER_CENTER,
                                                format!("{:.0}mm", fmm),
                                                FontId::proportional(10.0),
                                                Color32::WHITE,
                                            );
                                        }
                                        let ev_badge = Rect::from_min_size(
                                            Pos2::new(
                                                thumb_rect.right() - 52.0,
                                                thumb_rect.top() + 4.0,
                                            ),
                                            Vec2::new(48.0, 16.0),
                                        );
                                        ui.painter().rect_filled(
                                            ev_badge,
                                            CornerRadius::same(4),
                                            Color32::from_rgba_unmultiplied(12, 14, 18, 200),
                                        );
                                        ui.painter().text(
                                            ev_badge.center(),
                                            Align2::CENTER_CENTER,
                                            format!("{:+.2} EV", frame.ev_offset),
                                            FontId::monospace(9.5),
                                            TEXT_PRIMARY,
                                        );

                                        ui.add_space(3.0);
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(&frame.label)
                                                    .size(11.5)
                                                    .color(if frame.enabled {
                                                        TEXT_PRIMARY
                                                    } else {
                                                        TEXT_MUTED
                                                    }),
                                            );
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    if frame.aligned {
                                                        draw_aligned_check(ui);
                                                    }
                                                },
                                            );
                                        });
                                    });
                                })
                                .response;
                            let outer = card_resp.interact(Sense::click());
                            if selected && self.scroll_to_selected_thumb {
                                outer.scroll_to_me(Some(Align::Center));
                                self.scroll_to_selected_thumb = false;
                            }
                            if dbl_clicked_card || outer.double_clicked() {
                                self.selected_frame = Some(i);
                                self.preview_dirty_tonemap = true;
                                let _ = self.worker.tx.send(WorkerCmd::LoadFullResFrame { view_idx: i });
                            } else if clicked_card || outer.clicked() {
                                // Toggle highlight on single-click (click again to clear highlight)
                                if self.selected_frame == Some(i) {
                                    self.selected_frame = None;
                                } else {
                                    self.selected_frame = Some(i);
                                }
                                self.preview_dirty_tonemap = true;
                            }
                        }
                    });
                    // Dedicated padding track below cards so the horizontal scrollbar never overlaps thumbnails
                    ui.add_space(16.0);
                    });
                });
            });
    }

    fn ui_center_viewport(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG_OBSIDIAN).inner_margin(Margin::same(12)))
            .show(ctx, |ui| {
                let avail = ui.available_rect_before_wrap();
                ui.painter()
                    .rect_filled(avail, CornerRadius::same(10), BG_VIEWPORT);
                ui.painter().rect_stroke(
                    avail,
                    CornerRadius::same(10),
                    Stroke::new(1.0_f32, BORDER_SLATE),
                    egui::StrokeKind::Inside,
                );

                // Keyboard shortcuts: Ctrl+Z undo, O = 360° Look, F = reset view, Esc = exit 360°
                if !ctx.wants_keyboard_input() && self.preview_linear.is_some() {
                    if ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::Z)) {
                        self.pop_undo();
                    }
                    if ctx.input(|i| i.key_pressed(egui::Key::O)) {
                        self.look360_mode = !self.look360_mode;
                        self.look360_dirty = true;
                    }
                    if ctx.input(|i| i.key_pressed(egui::Key::F)) {
                        if self.look360_mode {
                            self.look360_yaw = 0.0;
                            self.look360_pitch = 0.0;
                            self.look360_fov_deg = 90.0;
                            self.look360_dirty = true;
                        } else {
                            self.zoom = 1.0;
                            self.pan = Vec2::ZERO;
                        }
                    }
                    if self.look360_mode && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                        self.look360_mode = false;
                    }
                }

                let vp_resp = ui.interact(avail, ui.id().with("vp_drag"), Sense::click_and_drag());
                let middle_down = ctx.input(|i| i.pointer.middle_down());
                let secondary_down = ctx.input(|i| i.pointer.secondary_down());
                if vp_resp.dragged() {
                    let delta = vp_resp.drag_delta();
                    if self.look360_mode {
                        let across =
                            (avail.width() * 0.5) / (self.look360_fov_deg.to_radians() * 0.5).tan();
                        self.look360_yaw -= (delta.x / across.max(1.0)).atan();
                        self.look360_pitch = (self.look360_pitch
                            + (delta.y / across.max(1.0)).atan())
                        .clamp(-1.52, 1.52);
                        self.look360_dirty = true;
                    } else if middle_down
                        || (self.brush_tool == ViewportBrushTool::None
                            && self.crop_drag_handle.is_none())
                    {
                        // Middle-mouse drag ALWAYS pans even while using Brush / Marquee / Clone Stamp / Crop Handles!
                        self.pan += delta;
                    }
                }
                // Only zoom the viewport when it is the topmost hovered widget (never behind Full-Res Inspector!)
                if vp_resp.hovered() {
                    let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.1 {
                        if self.look360_mode {
                            self.look360_fov_deg =
                                (self.look360_fov_deg * (1.0 - scroll * 0.0015)).clamp(20.0, 120.0);
                            self.look360_dirty = true;
                        } else {
                            let old_zoom = self.zoom;
                            let new_zoom = (old_zoom * (1.0 + scroll * 0.002)).clamp(0.4, 8.0);
                            // Zoom toward the mouse cursor position
                            if let Some(pointer) = ctx.input(|i| i.pointer.hover_pos()) {
                                let offset = pointer - (avail.center() + self.pan);
                                let ratio = new_zoom / old_zoom;
                                self.pan += offset * (1.0 - ratio);
                            }
                            self.zoom = new_zoom;
                            if self.viewport_res_mode == ViewportResMode::Adaptive {
                                let now = ctx.input(|i| i.time);
                                self.zoom_debounce_until = Some(now + 0.35);
                            }
                        }
                    }
                }

                // Adaptive viewport resolution: automatically sharpen when zooming in (2K -> 4K -> 8K)
                if !self.look360_mode
                    && self.viewport_res_mode == ViewportResMode::Adaptive
                    && let Some(until) = self.zoom_debounce_until
                {
                    let now = ctx.input(|i| i.time);
                    if now >= until {
                        if !self.busy && self.preview_linear.is_some() {
                            self.zoom_debounce_until = None;
                            let desired = self.target_preview_width();
                            if desired.abs_diff(self.active_preview_width) > 128 {
                                self.trigger_preview(false);
                            }
                        }
                    } else {
                        ctx.request_repaint_after(std::time::Duration::from_millis(80));
                    }
                }

                if self.active_tab == WorkspaceTab::Vfx && self.vfx_mode {
                    self.ui_vfx_tab_viewport(ctx, ui, avail);
                } else if self.look360_mode && self.preview_linear.is_some() {
                    let render_w = (avail.width().round() as usize).clamp(480, 1120);
                    let render_h = (avail.height().round() as usize).clamp(300, 680);
                    if self.look360_dirty || self.look360_texture.is_none() {
                        self.rebuild_look360_texture(ctx, render_w, render_h);
                    }
                    if let Some(ref tex) = self.look360_texture {
                        let clipped = ui.painter().with_clip_rect(avail.shrink(2.0));
                        clipped.image(
                            tex.id(),
                            avail.shrink(2.0),
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    }
                    // Top-left 360° Look HUD badge
                    egui::Area::new(egui::Id::new("rustorama_look360_hud"))
                        .fixed_pos(avail.min + Vec2::new(14.0, 12.0))
                        .show(ctx, |ui| {
                            Frame::new()
                                .fill(Color32::from_rgba_unmultiplied(18, 21, 28, 224))
                                .stroke(Stroke::new(1.0_f32, ACCENT_CYAN))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(10, 5))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "360° LOOK  ·  Yaw {:+.0}°  Pitch {:+.0}°  FoV {:.0}°",
                                                (self.look360_yaw.to_degrees() + 180.0).rem_euclid(360.0) - 180.0,
                                                self.look360_pitch.to_degrees(),
                                                self.look360_fov_deg
                                            ))
                                            .monospace()
                                            .size(11.5)
                                            .color(ACCENT_CYAN),
                                        );
                                        if ui
                                            .small_button("Reset (F)")
                                            .on_hover_text("Look straight ahead at horizon level (Yaw 0°, Pitch 0°, FoV 90°).")
                                            .clicked()
                                        {
                                            self.look360_yaw = 0.0;
                                            self.look360_pitch = 0.0;
                                            self.look360_fov_deg = 90.0;
                                            self.look360_dirty = true;
                                        }
                                        if ui
                                            .small_button("Exit (O)")
                                            .on_hover_text("Return to flat equirectangular/panorama view.")
                                            .clicked()
                                        {
                                            self.look360_mode = false;
                                        }
                                    });
                                });
                        });
                } else if let Some(ref tex) = self.preview_texture {
                    let tex_sz = tex.size_vec2();
                    let fit_scale = ((avail.width() - 16.0) / tex_sz.x)
                        .min((avail.height() - 16.0) / tex_sz.y);
                    let draw_sz = tex_sz * fit_scale * self.zoom;
                    // Clamp pan so the image can never be dragged off-screen into empty void
                    let max_pan_x = ((draw_sz.x - avail.width()) * 0.5 + 32.0).max(0.0);
                    let max_pan_y = ((draw_sz.y - avail.height()) * 0.5 + 32.0).max(0.0);
                    self.pan.x = if draw_sz.x <= avail.width() {
                        0.0
                    } else {
                        self.pan.x.clamp(-max_pan_x, max_pan_x)
                    };
                    self.pan.y = if draw_sz.y <= avail.height() {
                        0.0
                    } else {
                        self.pan.y.clamp(-max_pan_y, max_pan_y)
                    };
                    let center = avail.center() + self.pan;
                    let img_rect = Rect::from_center_size(center, draw_sz);
                    let clipped = ui.painter().with_clip_rect(avail.shrink(2.0));
                    clipped.image(
                        tex.id(),
                        img_rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );

                    // Interactive Brush-Guided Gen Fill (Brush / Rect / Circle / Lasso, Right-click erase)
                    // and Clone Stamp (with static anchor crosshair + moving live-sample crosshair!)
                    if self.brush_tool != ViewportBrushTool::None && !middle_down {
                        let alt_held = ctx.input(|i| i.modifiers.alt);
                        let hover_pos = ctx.input(|i| i.pointer.hover_pos());
                        let active_col = match self.brush_tool {
                            ViewportBrushTool::GenFillSample => Color32::from_rgb(248, 113, 113),
                            ViewportBrushTool::GenFillTarget => Color32::from_rgb(74, 222, 128),
                            ViewportBrushTool::CloneStamp => ACCENT_CYAN,
                            ViewportBrushTool::None => Color32::WHITE,
                        };

                        if let Some(hover) = hover_pos
                            && vp_resp.hovered()
                            && (self.brush_tool == ViewportBrushTool::CloneStamp
                                || self.mask_shape == MaskShapeTool::Brush)
                        {
                            let screen_r =
                                (self.brush_radius_px * fit_scale * self.zoom).clamp(4.0, 220.0);
                            let col = if secondary_down {
                                Color32::from_rgb(220, 220, 220)
                            } else {
                                active_col
                            };
                            clipped.circle_stroke(hover, screen_r, Stroke::new(1.5_f32, col));
                        }

                        // Clone Stamp dual crosshairs:
                        // 1) Static cyan crosshair at Alt+Click source anchor
                        // 2) Second floating amber crosshair tracking the LIVE sampled position as brush moves!
                        if self.brush_tool == ViewportBrushTool::CloneStamp
                            && let Some(su) = self.clone_source_uv
                        {
                            let sp = Pos2::new(
                                img_rect.min.x + su[0] * img_rect.width(),
                                img_rect.min.y + su[1] * img_rect.height(),
                            );
                            clipped.line_segment(
                                [sp - Vec2::new(8.0, 0.0), sp + Vec2::new(8.0, 0.0)],
                                Stroke::new(1.5_f32, ACCENT_CYAN),
                            );
                            clipped.line_segment(
                                [sp - Vec2::new(0.0, 8.0), sp + Vec2::new(0.0, 8.0)],
                                Stroke::new(1.5_f32, ACCENT_CYAN),
                            );
                            if let (Some(hover), Some(off)) = (hover_pos, self.clone_stroke_offset_uv) {
                                let hu = ((hover.x - img_rect.min.x) / img_rect.width()).clamp(0.0, 1.0);
                                let hv = ((hover.y - img_rect.min.y) / img_rect.height()).clamp(0.0, 1.0);
                                let live_p = Pos2::new(
                                    img_rect.min.x + (hu + off[0]).clamp(0.0, 1.0) * img_rect.width(),
                                    img_rect.min.y + (hv + off[1]).clamp(0.0, 1.0) * img_rect.height(),
                                );
                                clipped.line_segment(
                                    [live_p - Vec2::new(9.0, 0.0), live_p + Vec2::new(9.0, 0.0)],
                                    Stroke::new(1.8_f32, ACCENT_AMBER),
                                );
                                clipped.line_segment(
                                    [live_p - Vec2::new(0.0, 9.0), live_p + Vec2::new(0.0, 9.0)],
                                    Stroke::new(1.8_f32, ACCENT_AMBER),
                                );
                                clipped.circle_stroke(live_p, 5.0, Stroke::new(1.2_f32, ACCENT_AMBER));
                            }
                        }

                        let is_genfill_brush = matches!(
                            self.brush_tool,
                            ViewportBrushTool::GenFillSample | ViewportBrushTool::GenFillTarget
                        );
                        let erasing = secondary_down || vp_resp.secondary_clicked();

                        // Marquee shapes (Rect / Circle / Lasso) for Generative Fill masks
                        if is_genfill_brush && self.mask_shape != MaskShapeTool::Brush {
                            if vp_resp.drag_started()
                                && let Some(pos) = vp_resp.interact_pointer_pos()
                                && img_rect.contains(pos)
                            {
                                let u = ((pos.x - img_rect.min.x) / img_rect.width()).clamp(0.0, 1.0);
                                let v = ((pos.y - img_rect.min.y) / img_rect.height()).clamp(0.0, 1.0);
                                self.marquee_start_uv = Some([u, v]);
                                self.marquee_erasing = erasing;
                                self.lasso_points_uv.clear();
                                self.lasso_points_uv.push([u, v]);
                            }
                            if vp_resp.dragged()
                                && let Some(pos) = vp_resp.interact_pointer_pos()
                                && let Some(start_uv) = self.marquee_start_uv
                            {
                                let u = ((pos.x - img_rect.min.x) / img_rect.width()).clamp(0.0, 1.0);
                                let v = ((pos.y - img_rect.min.y) / img_rect.height()).clamp(0.0, 1.0);
                                let p0 = Pos2::new(
                                    img_rect.min.x + start_uv[0] * img_rect.width(),
                                    img_rect.min.y + start_uv[1] * img_rect.height(),
                                );
                                let p1 = Pos2::new(
                                    img_rect.min.x + u * img_rect.width(),
                                    img_rect.min.y + v * img_rect.height(),
                                );
                                let stroke_col = if self.marquee_erasing {
                                    Color32::from_rgb(230, 230, 230)
                                } else {
                                    active_col
                                };
                                match self.mask_shape {
                                    MaskShapeTool::Rect => {
                                        let r = Rect::from_two_pos(p0, p1);
                                        clipped.rect_stroke(r, CornerRadius::ZERO, Stroke::new(1.8_f32, stroke_col), egui::StrokeKind::Middle);
                                    }
                                    MaskShapeTool::Circle => {
                                        // Center-out radius from the initial mouse click point!
                                        let rad = p1.distance(p0).max(2.0);
                                        clipped.circle_stroke(p0, rad, Stroke::new(1.8_f32, stroke_col));
                                    }
                                    MaskShapeTool::Lasso => {
                                        if self.lasso_points_uv.last().map_or(true, |last| {
                                            (last[0] - u).hypot(last[1] - v) > 0.003
                                        }) {
                                            self.lasso_points_uv.push([u, v]);
                                        }
                                        let pts: Vec<Pos2> = self
                                            .lasso_points_uv
                                            .iter()
                                            .map(|pt| {
                                                Pos2::new(
                                                    img_rect.min.x + pt[0] * img_rect.width(),
                                                    img_rect.min.y + pt[1] * img_rect.height(),
                                                )
                                            })
                                            .collect();
                                        if pts.len() >= 2 {
                                            clipped.add(egui::Shape::line(pts, Stroke::new(1.8_f32, stroke_col)));
                                        }
                                    }
                                    MaskShapeTool::Brush => {}
                                }
                            }
                            if vp_resp.drag_stopped()
                                && let Some(start_uv) = self.marquee_start_uv.take()
                                && let Some(pos) = vp_resp.interact_pointer_pos()
                                && let Some(ref lin) = self.preview_linear
                            {
                                let w = lin.width as usize;
                                let h = lin.height as usize;
                                let u1 = ((pos.x - img_rect.min.x) / img_rect.width()).clamp(0.0, 1.0);
                                let v1 = ((pos.y - img_rect.min.y) / img_rect.height()).clamp(0.0, 1.0);
                                self.push_undo(false);
                                let is_sample = self.brush_tool == ViewportBrushTool::GenFillSample;
                                let erase_mode = self.marquee_erasing;
                                let mut apply_px = |idx: usize| {
                                    if erase_mode {
                                        self.genfill_sample_mask[idx] = 0;
                                        self.genfill_target_mask[idx] = 0;
                                    } else if is_sample {
                                        self.genfill_sample_mask[idx] = 255;
                                        self.genfill_target_mask[idx] = 0;
                                    } else {
                                        self.genfill_target_mask[idx] = 255;
                                        self.genfill_sample_mask[idx] = 0;
                                    }
                                };
                                match self.mask_shape {
                                    MaskShapeTool::Rect => {
                                        let x0 = ((start_uv[0].min(u1)) * w as f32).floor() as usize;
                                        let x1 = ((start_uv[0].max(u1)) * w as f32).ceil().min(w as f32) as usize;
                                        let y0 = ((start_uv[1].min(v1)) * h as f32).floor() as usize;
                                        let y1 = ((start_uv[1].max(v1)) * h as f32).ceil().min(h as f32) as usize;
                                        for py in y0..y1 {
                                            for px in x0..x1 {
                                                apply_px(py * w + px);
                                            }
                                        }
                                    }
                                    MaskShapeTool::Circle => {
                                        // Center-out circle expanding from initial click point `start_uv`
                                        let cx = start_uv[0] * w as f32;
                                        let cy = start_uv[1] * h as f32;
                                        let ex = u1 * w as f32;
                                        let ey = v1 * h as f32;
                                        let rad = (ex - cx).hypot(ey - cy).max(1.0);
                                        let x0 = (cx - rad).floor().max(0.0) as usize;
                                        let x1 = (cx + rad).ceil().min(w as f32) as usize;
                                        let y0 = (cy - rad).floor().max(0.0) as usize;
                                        let y1 = (cy + rad).ceil().min(h as f32) as usize;
                                        for py in y0..y1 {
                                            for px in x0..x1 {
                                                if (px as f32 - cx).hypot(py as f32 - cy) <= rad {
                                                    apply_px(py * w + px);
                                                }
                                            }
                                        }
                                    }
                                    MaskShapeTool::Lasso => {
                                        let poly: Vec<[f32; 2]> = self
                                            .lasso_points_uv
                                            .iter()
                                            .map(|pt| [pt[0] * w as f32, pt[1] * h as f32])
                                            .collect();
                                        if poly.len() >= 3 {
                                            let mut min_x = w as f32;
                                            let mut max_x = 0.0_f32;
                                            let mut min_y = h as f32;
                                            let mut max_y = 0.0_f32;
                                            for p in &poly {
                                                min_x = min_x.min(p[0]);
                                                max_x = max_x.max(p[0]);
                                                min_y = min_y.min(p[1]);
                                                max_y = max_y.max(p[1]);
                                            }
                                            let x0 = min_x.floor().max(0.0) as usize;
                                            let x1 = max_x.ceil().min(w as f32) as usize;
                                            let y0 = min_y.floor().max(0.0) as usize;
                                            let y1 = max_y.ceil().min(h as f32) as usize;
                                            for py in y0..y1 {
                                                let fy = py as f32 + 0.5;
                                                for px in x0..x1 {
                                                    let fx = px as f32 + 0.5;
                                                    // Ray-casting point-in-polygon
                                                    let mut inside = false;
                                                    let mut j = poly.len() - 1;
                                                    for i in 0..poly.len() {
                                                        let yi = poly[i][1];
                                                        let yj = poly[j][1];
                                                        if ((yi > fy) != (yj > fy))
                                                            && (fx
                                                                < (poly[j][0] - poly[i][0])
                                                                    * (fy - yi)
                                                                    / (yj - yi + 1e-6)
                                                                    + poly[i][0])
                                                        {
                                                            inside = !inside;
                                                        }
                                                        j = i;
                                                    }
                                                    if inside {
                                                        apply_px(py * w + px);
                                                    }
                                                }
                                            }
                                        }
                                        self.lasso_points_uv.clear();
                                    }
                                    MaskShapeTool::Brush => {}
                                }
                                self.preview_dirty_tonemap = true;
                            }
                        } else if (vp_resp.clicked() || vp_resp.secondary_clicked() || vp_resp.dragged())
                            && let Some(pos) = vp_resp.interact_pointer_pos()
                            && img_rect.contains(pos)
                            && self.preview_linear.is_some()
                        {
                            let u = ((pos.x - img_rect.min.x) / img_rect.width()).clamp(0.0, 0.9999);
                            let v =
                                ((pos.y - img_rect.min.y) / img_rect.height()).clamp(0.0, 0.9999);

                            match self.brush_tool {
                                ViewportBrushTool::GenFillSample
                                | ViewportBrushTool::GenFillTarget => {
                                    if vp_resp.drag_started() || vp_resp.clicked() || vp_resp.secondary_clicked() {
                                        self.push_undo(false);
                                    }
                                    let (w, h) = {
                                        let lin = self.preview_linear.as_ref().unwrap();
                                        (lin.width as i32, lin.height as i32)
                                    };
                                    let cx = u * w as f32;
                                    let cy = v * h as f32;
                                    let r_px = self.brush_radius_px;
                                    let inner_r = r_px * self.brush_hardness.clamp(0.0, 0.99);
                                    let ri = r_px.ceil() as i32;
                                    let is_sample =
                                        self.brush_tool == ViewportBrushTool::GenFillSample;
                                    let y0 = (cy.floor() as i32 - ri).max(0);
                                    let y1 = (cy.ceil() as i32 + ri).min(h - 1);
                                    let x0 = (cx.floor() as i32 - ri).max(0);
                                    let x1 = (cx.ceil() as i32 + ri).min(w - 1);
                                    for py in y0..=y1 {
                                        for px in x0..=x1 {
                                            let dist = (px as f32 - cx).hypot(py as f32 - cy);
                                            if dist > r_px {
                                                continue;
                                            }
                                            let alpha = if dist <= inner_r {
                                                255u8
                                            } else {
                                                let t = ((dist - inner_r) / (r_px - inner_r).max(1e-4)).clamp(0.0, 1.0);
                                                let smooth = 1.0 - t * t * (3.0 - 2.0 * t);
                                                (smooth * 255.0).round() as u8
                                            };
                                            let idx = (py * w + px) as usize;
                                            if erasing {
                                                self.genfill_sample_mask[idx] =
                                                    self.genfill_sample_mask[idx].saturating_sub(alpha);
                                                self.genfill_target_mask[idx] =
                                                    self.genfill_target_mask[idx].saturating_sub(alpha);
                                            } else if is_sample {
                                                self.genfill_sample_mask[idx] =
                                                    self.genfill_sample_mask[idx].max(alpha);
                                                self.genfill_target_mask[idx] =
                                                    self.genfill_target_mask[idx].saturating_sub(alpha);
                                            } else {
                                                self.genfill_target_mask[idx] =
                                                    self.genfill_target_mask[idx].max(alpha);
                                                self.genfill_sample_mask[idx] =
                                                    self.genfill_sample_mask[idx].saturating_sub(alpha);
                                            }
                                        }
                                    }
                                    self.preview_dirty_tonemap = true;
                                }
                                ViewportBrushTool::CloneStamp => {
                                    if alt_held {
                                        self.clone_source_uv = Some([u, v]);
                                        self.clone_stroke_offset_uv = None;
                                        self.status_msg = "Clone Stamp source anchor set.".into();
                                    } else if let Some(src_uv) = self.clone_source_uv {
                                        if vp_resp.drag_started() || vp_resp.clicked() {
                                            self.push_undo(true);
                                            self.clone_stroke_offset_uv =
                                                Some([src_uv[0] - u, src_uv[1] - v]);
                                        }
                                        let off = self
                                            .clone_stroke_offset_uv
                                            .unwrap_or([src_uv[0] - u, src_uv[1] - v]);
                                        let wrap_x = self.projection == OutputProjection::Equirectangular;
                                        let mut dirty_box: Option<(usize, usize, usize, usize)> = None;
                                        if let Some(ref mut lin) = self.preview_linear {
                                            let cx = u * lin.width as f32;
                                            let cy = v * lin.height as f32;
                                            let su = if wrap_x {
                                                (u + off[0]).rem_euclid(1.0)
                                            } else {
                                                (u + off[0]).clamp(0.0, 0.9999)
                                            };
                                            let sv = (v + off[1]).clamp(0.0, 0.9999);
                                            let sx = su * lin.width as f32;
                                            let sy = sv * lin.height as f32;
                                            stitch_engine::apply_clone_stamp_dab_wrapped(
                                                lin,
                                                sx,
                                                sy,
                                                cx,
                                                cy,
                                                self.brush_radius_px,
                                                self.clone_feather,
                                                wrap_x,
                                            );
                                            self.post_edits.retouch_strokes.push(
                                                stitch_core::model::RetouchStroke {
                                                    src_uv: [su, sv],
                                                    dst_uv: [u, v],
                                                    radius_u: self.brush_radius_px / lin.width.max(1) as f32,
                                                    hardness: (1.0 - self.clone_feather).clamp(0.05, 0.95),
                                                    wrap_x,
                                                },
                                            );
                                            self.preview_linear_gen = self.preview_linear_gen.wrapping_add(1);
                                            let r = self.brush_radius_px.ceil() as usize + 2;
                                            let x0 = (cx.floor() as usize).saturating_sub(r);
                                            let y0 = (cy.floor() as usize).saturating_sub(r);
                                            let x1 = (cx.ceil() as usize + r).min(lin.width as usize - 1);
                                            let y1 = (cy.ceil() as usize + r).min(lin.height as usize - 1);
                                            dirty_box = Some((x0, y0, x1, y1));
                                        }
                                        // 60 FPS partial GPU texture upload — updates ONLY the touched dab!
                                        if let Some((x0, y0, x1, y1)) = dirty_box {
                                            if wrap_x && (x0 == 0 || x1 + 1 >= self.preview_linear.as_ref().map(|l| l.width as usize).unwrap_or(0)) {
                                                self.preview_dirty_tonemap = true;
                                            } else {
                                                self.patch_preview_texture_region(x0, y0, x1, y1);
                                            }
                                        }
                                    }
                                }
                                ViewportBrushTool::None => {}
                            }
                        }
                    }

                    // Interactive Photoshop-style Manual Crop overlay with draggable corner & edge handles
                    if self.crop_fill_mode == CropFillMode::Manual
                        && self.brush_tool == ViewportBrushTool::None
                    {
                        let [u0, v0, u1, v1] = self.manual_crop_uv;
                        let crop_rect = Rect::from_min_max(
                            Pos2::new(
                                img_rect.min.x + u0 * img_rect.width(),
                                img_rect.min.y + v0 * img_rect.height(),
                            ),
                            Pos2::new(
                                img_rect.min.x + u1 * img_rect.width(),
                                img_rect.min.y + v1 * img_rect.height(),
                            ),
                        );

                        // Darkened scrim outside the crop box
                        let scrim = Color32::from_rgba_unmultiplied(6, 8, 12, 165);
                        if crop_rect.min.y > img_rect.min.y {
                            clipped.rect_filled(
                                Rect::from_min_max(
                                    img_rect.min,
                                    Pos2::new(img_rect.max.x, crop_rect.min.y),
                                ),
                                CornerRadius::ZERO,
                                scrim,
                            );
                        }
                        if crop_rect.max.y < img_rect.max.y {
                            clipped.rect_filled(
                                Rect::from_min_max(
                                    Pos2::new(img_rect.min.x, crop_rect.max.y),
                                    img_rect.max,
                                ),
                                CornerRadius::ZERO,
                                scrim,
                            );
                        }
                        if crop_rect.min.x > img_rect.min.x {
                            clipped.rect_filled(
                                Rect::from_min_max(
                                    Pos2::new(img_rect.min.x, crop_rect.min.y),
                                    Pos2::new(crop_rect.min.x, crop_rect.max.y),
                                ),
                                CornerRadius::ZERO,
                                scrim,
                            );
                        }
                        if crop_rect.max.x < img_rect.max.x {
                            clipped.rect_filled(
                                Rect::from_min_max(
                                    Pos2::new(crop_rect.max.x, crop_rect.min.y),
                                    Pos2::new(img_rect.max.x, crop_rect.max.y),
                                ),
                                CornerRadius::ZERO,
                                scrim,
                            );
                        }

                        // Rule-of-thirds interior guide lines
                        let grid_stroke =
                            Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 64));
                        for k in 1..=2 {
                            let t = k as f32 / 3.0;
                            let gx = crop_rect.min.x + crop_rect.width() * t;
                            let gy = crop_rect.min.y + crop_rect.height() * t;
                            clipped.line_segment(
                                [Pos2::new(gx, crop_rect.min.y), Pos2::new(gx, crop_rect.max.y)],
                                grid_stroke,
                            );
                            clipped.line_segment(
                                [Pos2::new(crop_rect.min.x, gy), Pos2::new(crop_rect.max.x, gy)],
                                grid_stroke,
                            );
                        }

                        // Bright amber crop border
                        clipped.rect_stroke(
                            crop_rect,
                            CornerRadius::ZERO,
                            Stroke::new(2.0_f32, ACCENT_AMBER),
                            egui::StrokeKind::Outside,
                        );

                        // 4 corner handles (0=TL, 1=TR, 2=BL, 3=BR) + 4 edge midpoints (4=T, 5=B, 6=L, 7=R)
                        let handles: [Pos2; 8] = [
                            crop_rect.left_top(),
                            crop_rect.right_top(),
                            crop_rect.left_bottom(),
                            crop_rect.right_bottom(),
                            Pos2::new(crop_rect.center().x, crop_rect.min.y),
                            Pos2::new(crop_rect.center().x, crop_rect.max.y),
                            Pos2::new(crop_rect.min.x, crop_rect.center().y),
                            Pos2::new(crop_rect.max.x, crop_rect.center().y),
                        ];

                        // Handle drag initiation & update
                        let primary_down = ctx.input(|i| i.pointer.primary_down());
                        let pointer_pos = ctx.input(|i| i.pointer.interact_pos());
                        if !primary_down {
                            self.crop_drag_handle = None;
                        } else if self.crop_drag_handle.is_none()
                            && ctx.input(|i| i.pointer.primary_pressed())
                            && let Some(pos) = pointer_pos
                        {
                            let mut best: Option<(usize, f32)> = None;
                            for (hi, &hp) in handles.iter().enumerate() {
                                let d = pos.distance(hp);
                                if d <= 18.0 && best.map(|(_, bd)| d < bd).unwrap_or(true) {
                                    best = Some((hi, d));
                                }
                            }
                            if let Some((hi, _)) = best {
                                self.crop_drag_handle = Some(hi);
                            }
                        }

                        if let (Some(hi), Some(pos)) = (self.crop_drag_handle, pointer_pos) {
                            let nu = ((pos.x - img_rect.min.x) / img_rect.width().max(1.0))
                                .clamp(0.0, 1.0);
                            let nv = ((pos.y - img_rect.min.y) / img_rect.height().max(1.0))
                                .clamp(0.0, 1.0);
                            let min_span = 0.04;
                            let [mut a0, mut b0, mut a1, mut b1] = self.manual_crop_uv;
                            match hi {
                                0 => {
                                    a0 = nu.min(a1 - min_span);
                                    b0 = nv.min(b1 - min_span);
                                }
                                1 => {
                                    a1 = nu.max(a0 + min_span);
                                    b0 = nv.min(b1 - min_span);
                                }
                                2 => {
                                    a0 = nu.min(a1 - min_span);
                                    b1 = nv.max(b0 + min_span);
                                }
                                3 => {
                                    a1 = nu.max(a0 + min_span);
                                    b1 = nv.max(b0 + min_span);
                                }
                                4 => b0 = nv.min(b1 - min_span),
                                5 => b1 = nv.max(b0 + min_span),
                                6 => a0 = nu.min(a1 - min_span),
                                7 => a1 = nu.max(a0 + min_span),
                                _ => {}
                            }
                            self.manual_crop_uv = [a0, b0, a1, b1];
                            if let Some(ref lin) = self.preview_linear {
                                self.custom_width =
                                    (((a1 - a0) * lin.width as f32).round() as u32).max(64);
                                self.custom_height =
                                    (((b1 - b0) * lin.height as f32).round() as u32).max(64);
                            }
                        }

                        // Draw L-bracket corners & edge pills
                        let arm = 12.0;
                        let thick = Stroke::new(3.2_f32, ACCENT_AMBER);
                        let lt = crop_rect.left_top();
                        let rt = crop_rect.right_top();
                        let lb = crop_rect.left_bottom();
                        let rb = crop_rect.right_bottom();
                        clipped.line_segment([lt, lt + Vec2::new(arm, 0.0)], thick);
                        clipped.line_segment([lt, lt + Vec2::new(0.0, arm)], thick);
                        clipped.line_segment([rt, rt + Vec2::new(-arm, 0.0)], thick);
                        clipped.line_segment([rt, rt + Vec2::new(0.0, arm)], thick);
                        clipped.line_segment([lb, lb + Vec2::new(arm, 0.0)], thick);
                        clipped.line_segment([lb, lb + Vec2::new(0.0, -arm)], thick);
                        clipped.line_segment([rb, rb + Vec2::new(-arm, 0.0)], thick);
                        clipped.line_segment([rb, rb + Vec2::new(0.0, -arm)], thick);
                        for (hi, &hp) in handles.iter().enumerate() {
                            let active = self.crop_drag_handle == Some(hi);
                            let r = if hi < 4 { 5.5 } else { 4.0 };
                            clipped.circle(
                                hp,
                                r,
                                if active { Color32::WHITE } else { ACCENT_AMBER },
                                Stroke::new(1.2_f32, Color32::from_rgb(16, 20, 26)),
                            );
                        }

                        // Live dimensions badge inside top-left of crop rect
                        if let Some(ref lin) = self.preview_linear {
                            let cw = (((self.manual_crop_uv[2] - self.manual_crop_uv[0])
                                * lin.width as f32)
                                .round() as usize)
                                .max(64);
                            let ch = (((self.manual_crop_uv[3] - self.manual_crop_uv[1])
                                * lin.height as f32)
                                .round() as usize)
                                .max(64);
                            let label = format!("Crop: {cw} × {ch} px  ·  Enter to Apply");
                            let badge_pos =
                                Pos2::new(crop_rect.min.x + 8.0, (crop_rect.min.y + 8.0).max(avail.min.y + 8.0));
                            let galley = clipped.layout_no_wrap(
                                label,
                                egui::FontId::monospace(11.5),
                                Color32::from_rgb(16, 20, 26),
                            );
                            let bg = Rect::from_min_size(
                                badge_pos - Vec2::new(4.0, 2.0),
                                galley.size() + Vec2::new(8.0, 4.0),
                            );
                            clipped.rect_filled(bg, CornerRadius::same(4), ACCENT_AMBER);
                            clipped.galley(badge_pos, galley, Color32::from_rgb(16, 20, 26));
                        }

                        if ctx.input(|i| i.key_pressed(egui::Key::Enter)) {
                            self.apply_manual_crop_now();
                        }
                    }

                    // Horizon & Center-Meridian Crosshair overlay (for leveling horizon & centering sun)
                    if self.horizon_drag_mode {
                        let ch_stroke = Stroke::new(1.2_f32, ACCENT_CYAN);
                        clipped.line_segment(
                            [
                                Pos2::new(img_rect.min.x, img_rect.center().y),
                                Pos2::new(img_rect.max.x, img_rect.center().y),
                            ],
                            ch_stroke,
                        );
                        clipped.line_segment(
                            [
                                Pos2::new(img_rect.center().x, img_rect.min.y),
                                Pos2::new(img_rect.center().x, img_rect.max.y),
                            ],
                            ch_stroke,
                        );
                    }

                    // Live HDR Pixel Inspector readout (Linear RGB + EV stops under cursor)
                    self.hover_pixel_info = None;
                    if let Some(hp) = vp_resp.hover_pos()
                        && img_rect.contains(hp)
                        && let Some(ref lin) = self.preview_linear
                    {
                        let u = ((hp.x - img_rect.min.x) / img_rect.width()).clamp(0.0, 0.9999);
                        let v = ((hp.y - img_rect.min.y) / img_rect.height()).clamp(0.0, 0.9999);
                        let px = (u * lin.width as f32) as u32;
                        let py = (v * lin.height as f32) as u32;
                        let p = lin.pixel(px, py);
                        if p[3] > 0.5 {
                            let luma = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(1e-6);
                            self.hover_pixel_info = Some(([p[0], p[1], p[2]], luma.log2()));
                        }
                    }
                    if let Some(([r, g, b], ev)) = self.hover_pixel_info {
                        let badge_text = format!(
                            "HDR Lin: {r:.3} {g:.3} {b:.3}  |  {ev:+.1} EV{}",
                            if r.max(g).max(b) > 16.0 { "  [SUN PEAK]" } else { "" }
                        );
                        let bpos = avail.min + Vec2::new(12.0, 10.0);
                        let galley = ui.painter().layout_no_wrap(
                            badge_text,
                            FontId::monospace(11.0),
                            TEXT_PRIMARY,
                        );
                        let brect = Rect::from_min_size(
                            bpos - Vec2::new(6.0, 3.0),
                            galley.size() + Vec2::new(12.0, 6.0),
                        );
                        ui.painter().rect_filled(
                            brect,
                            CornerRadius::same(5),
                            Color32::from_rgba_unmultiplied(16, 19, 25, 220),
                        );
                        ui.painter().rect_stroke(
                            brect,
                            CornerRadius::same(5),
                            Stroke::new(0.8_f32, BORDER_SLATE),
                            egui::StrokeKind::Inside,
                        );
                        ui.painter().galley(bpos, galley, TEXT_PRIMARY);
                    }

                    // Clicking on the stitched preview highlights the contributing filmstrip frame
                    if self.brush_tool == ViewportBrushTool::None
                        && self.crop_fill_mode != CropFillMode::Manual
                        && vp_resp.clicked()
                        && let Some(click_pos) = vp_resp.interact_pointer_pos()
                        && let Some(ref lin) = self.preview_linear
                    {
                        if img_rect.contains(click_pos) && !self.preview_label_grid.is_empty() {
                            let u = ((click_pos.x - img_rect.min.x) / img_rect.width())
                                .clamp(0.0, 0.9999);
                            let v = ((click_pos.y - img_rect.min.y) / img_rect.height())
                                .clamp(0.0, 0.9999);
                            let px = (u * lin.width as f32) as usize;
                            let py = (v * lin.height as f32) as usize;
                            let idx = py * (lin.width as usize) + px;
                            if let Some(&lbl) = self.preview_label_grid.get(idx) {
                                if lbl != u16::MAX {
                                    // Map dense active-view index back to full filmstrip index
                                    let active_indices: Vec<usize> = self
                                        .frames
                                        .iter()
                                        .enumerate()
                                        .filter_map(|(fi, f)| f.enabled.then_some(fi))
                                        .collect();
                                    let mapped = active_indices.get(lbl as usize).copied();
                                    if self.selected_frame == mapped {
                                        self.selected_frame = None;
                                    } else {
                                        self.selected_frame = mapped;
                                        self.scroll_to_selected_thumb = true;
                                    }
                                    self.preview_dirty_tonemap = true;
                                } else {
                                    self.selected_frame = None;
                                    self.preview_dirty_tonemap = true;
                                }
                            }
                        } else if self.selected_frame.is_some() {
                            self.selected_frame = None;
                            self.preview_dirty_tonemap = true;
                        }
                    }
                } else {
                    ui.scope_builder(egui::UiBuilder::new().max_rect(avail), |ui| {
                        ui.centered_and_justified(|ui| {
                            ui.vertical_centered(|ui| {
                                ui.add_space(avail.height() * 0.30);
                                ui.label(
                                    RichText::new("Drop Panorama or HDR Bracket Frames Here")
                                        .size(20.0)
                                        .strong()
                                        .color(TEXT_PRIMARY),
                                );
                                ui.add_space(6.0);
                                ui.label(
                                    RichText::new("DNG / RAW · JPEG · PNG · TIFF · 32-bit EXR / HDR  |  GPU Vulkan / DX12")
                                        .size(13.0)
                                        .color(TEXT_MUTED),
                                );
                                ui.add_space(12.0);
                                ui.horizontal(|ui| {
                                    ui.add_space((avail.width() - 220.0).max(0.0) * 0.5);
                                    ui.label(RichText::new("Bracketing:").color(TEXT_MUTED));
                                    for b in [1usize, 3, 5] {
                                        ui.selectable_value(
                                            &mut self.brackets_per_view,
                                            b,
                                            if b == 1 { "Single".into() } else { format!("{b}-Bracket HDR") },
                                        );
                                    }
                                });
                                ui.add_space(12.0);
                                ui.horizontal(|ui| {
                                    ui.add_space((avail.width() - 290.0).max(0.0) * 0.5);
                                    if ui.button("  Open Images...  ").clicked()
                                        && let Some(files) = rfd::FileDialog::new()
                                            .set_title("Select Panorama / HDR / DNG RAW Images")
                                            .add_filter("All Supported Images & RAW", IMAGE_EXTENSIONS)
                                            .add_filter("DNG / Camera RAW", &["dng", "arw", "cr2", "cr3", "nef", "raf", "orf", "rw2", "pef", "srw"])
                                            .pick_files()
                                    {
                                        self.load_images(files, !self.focus_mode);
                                    }
                                    if ui.button("  Load Boat Demo (6×10MP)  ").clicked() {
                                        let demo = find_boat_demo_paths();
                                        if !demo.is_empty() {
                                            self.load_images(demo, true);
                                        } else {
                                            self.last_error = Some("Boat demo images not found in test_data/boat/".into());
                                        }
                                    }
                                });
                            });
                        });
                    });
                }

                // Prominent centered HUD progress bar with animated camera aperture inside the viewport whenever busy
                if self.busy {
                    ctx.request_repaint();
                    let hud_w = 460.0_f32.min(avail.width() - 48.0);
                    let hud_rect = Rect::from_center_size(avail.center(), Vec2::new(hud_w, 96.0));
                    let time_s = ctx.input(|i| i.time);
                    egui::Area::new(egui::Id::new("rustorama_viewport_progress"))
                        .fixed_pos(hud_rect.min)
                        .show(ctx, |ui| {
                            Frame::new()
                                .fill(Color32::from_rgba_unmultiplied(18, 21, 28, 244))
                                .stroke(Stroke::new(1.2_f32, ACCENT_AMBER))
                                .corner_radius(CornerRadius::same(12))
                                .inner_margin(Margin::same(14))
                                .show(ui, |ui| {
                                    ui.set_width(hud_w - 28.0);
                                    ui.horizontal(|ui| {
                                        draw_animated_aperture_progress(
                                            ui,
                                            52.0,
                                            time_s,
                                            self.progress,
                                        );
                                        ui.add_space(10.0);
                                        ui.vertical(|ui| {
                                            ui.horizontal(|ui| {
                                                ui.label(
                                                    RichText::new(&self.status_msg)
                                                        .size(12.5)
                                                        .strong()
                                                        .color(Color32::WHITE),
                                                );
                                                ui.with_layout(
                                                    Layout::right_to_left(Align::Center),
                                                    |ui| {
                                                        if ui
                                                            .add(
                                                                egui::Button::new(
                                                                    RichText::new("Cancel")
                                                                        .size(11.0)
                                                                        .color(Color32::from_rgb(248, 113, 113)),
                                                                )
                                                                .stroke(Stroke::new(
                                                                    0.8_f32,
                                                                    Color32::from_rgb(248, 113, 113),
                                                                )),
                                                            )
                                                            .on_hover_text("Cancel the running background operation.")
                                                            .clicked()
                                                        {
                                                            self.worker.cancel_flag.store(
                                                                true,
                                                                std::sync::atomic::Ordering::Relaxed,
                                                            );
                                                            self.status_msg = "Cancelling...".into();
                                                        }
                                                        ui.label(
                                                            RichText::new(format!(
                                                                "{:.0}%",
                                                                self.progress * 100.0
                                                            ))
                                                            .monospace()
                                                            .size(14.0)
                                                            .strong()
                                                            .color(ACCENT_AMBER),
                                                        );
                                                    },
                                                );
                                            });
                                            ui.add_space(8.0);
                                            let bar_rect = ui
                                                .allocate_exact_size(
                                                    Vec2::new(ui.available_width(), 10.0),
                                                    Sense::hover(),
                                                )
                                                .0;
                                            ui.painter().rect_filled(
                                                bar_rect,
                                                CornerRadius::same(5),
                                                BG_ELEVATED,
                                            );
                                            let fw =
                                                bar_rect.width() * self.progress.clamp(0.02, 1.0);
                                            ui.painter().rect_filled(
                                                Rect::from_min_size(
                                                    bar_rect.min,
                                                    Vec2::new(fw, 10.0),
                                                ),
                                                CornerRadius::same(5),
                                                ACCENT_AMBER,
                                            );
                                        });
                                    });
                                });
                        });
                }

                // Floating bottom-center viewport control pill bar
                let pill_w = (if self.vfx_mode { 1175.0_f32 } else { 1090.0_f32 }).min(avail.width() - 16.0);
                let pill_rect = Rect::from_center_size(
                    Pos2::new(avail.center().x, avail.bottom() - 32.0),
                    Vec2::new(pill_w, 40.0),
                );
                egui::Area::new(egui::Id::new("rustorama_floating_pill"))
                    .fixed_pos(pill_rect.min)
                    .show(ctx, |ui| {
                        Frame::new()
                            .fill(Color32::from_rgba_unmultiplied(24, 27, 34, 238))
                            .stroke(Stroke::new(1.0_f32, BORDER_SLATE))
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::symmetric(12, 7))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let prev_res = self.viewport_res_mode;
                                    let res_label = self.viewport_res_pill_label();
                                    let res_combo = egui::ComboBox::from_id_salt("vp_res_mode")
                                        .selected_text(res_label)
                                        .width(110.0)
                                        .show_ui(ui, |ui| {
                                            for mode in ViewportResMode::ALL {
                                                ui.selectable_value(
                                                    &mut self.viewport_res_mode,
                                                    mode,
                                                    mode.menu_label(),
                                                );
                                            }
                                        });
                                    res_combo.response.on_hover_text(
                                        "Viewport Preview Resolution:\n• Preview (2K): fastest GPU updates\n• Adaptive: starts at 2K and automatically sharpens to 4K (>1.3× zoom) and 8K (>2.5× zoom)\n• High Res (8K): maximum interactive GPU viewport texture (full 16K–30K tiled renders are exported on the Render tab)",
                                    );
                                    if self.viewport_res_mode != prev_res {
                                        self.zoom_debounce_until = None;
                                        self.trigger_preview(false);
                                    }

                                    ui.label(RichText::new("|").color(BORDER_SLATE));

                                    let prev_proj = self.projection;
                                    let proj_combo = egui::ComboBox::from_id_salt("vp_proj")
                                        .selected_text(self.projection.label())
                                        .width(118.0)
                                        .show_ui(ui, |ui| {
                                            for p in OutputProjection::ALL {
                                                ui.selectable_value(
                                                    &mut self.projection,
                                                    p,
                                                    p.label(),
                                                );
                                            }
                                        });
                                    proj_combo.response.on_hover_text(
                                        "Output panorama projection (Equirectangular 2:1 for 360° HDRIs & backplates, Cylindrical, Rectilinear, Stereographic, Little Planet, Fisheye).",
                                    );
                                    if self.projection != prev_proj {
                                        match self.projection {
                                            OutputProjection::Cylindrical => {
                                                self.fov_deg = [150.0, 65.0];
                                            }
                                            OutputProjection::Equirectangular => {
                                                self.fov_deg = [360.0, 180.0];
                                            }
                                            OutputProjection::Rectilinear => {
                                                self.fov_deg = [110.0, 65.0];
                                            }
                                            OutputProjection::Mercator => {
                                                self.fov_deg = [180.0, 90.0];
                                            }
                                            OutputProjection::Stereographic => {
                                                self.fov_deg = [165.0, 85.0];
                                            }
                                            OutputProjection::StereographicDown => {
                                                self.fov_deg = [270.0, 270.0];
                                            }
                                            OutputProjection::Fisheye => {
                                                self.fov_deg = [180.0, 180.0];
                                            }
                                        }
                                        self.trigger_preview(false);
                                    }

                                    let look_btn = egui::Button::new(
                                        RichText::new("360° Look")
                                            .size(12.0)
                                            .strong()
                                            .color(if self.look360_mode {
                                                Color32::from_rgb(16, 20, 26)
                                            } else {
                                                TEXT_PRIMARY
                                            }),
                                    )
                                    .fill(if self.look360_mode {
                                        ACCENT_CYAN
                                    } else {
                                        BG_ELEVATED
                                    })
                                    .stroke(Stroke::new(
                                        1.0_f32,
                                        if self.look360_mode {
                                            ACCENT_CYAN
                                        } else {
                                            BORDER_SLATE
                                        },
                                    ))
                                    .corner_radius(CornerRadius::same(6));
                                    if ui
                                        .add_enabled(self.preview_linear.is_some(), look_btn)
                                        .on_hover_text(
                                            "Interactive 360° Spherical Viewer (Shortcut: O).\nDrag to look around inside the panorama, scroll to zoom FoV, press F to look straight ahead.",
                                        )
                                        .clicked()
                                    {
                                        self.look360_mode = !self.look360_mode;
                                        self.look360_dirty = true;
                                    }

                                    ui.label(RichText::new("|").color(BORDER_SLATE));

                                    ui.label(
                                        RichText::new(format!(
                                            "EV: {:+.1}",
                                            self.exposure_ev
                                        ))
                                        .monospace()
                                        .size(12.0),
                                    )
                                    .on_hover_text("Scene-linear HDR exposure preview in stops (multiplies 32-bit linear pixels by 2^EV before tone mapping).");
                                    let ev_resp = ui
                                        .add(
                                            egui::Slider::new(&mut self.exposure_ev, -4.0..=4.0)
                                                .show_value(false),
                                        )
                                        .on_hover_text("Adjust linear HDR preview exposure (-4.0 to +4.0 EV). Double-click to reset to 0.0 EV.");
                                    if ev_resp.double_clicked() {
                                        self.exposure_ev = 0.0;
                                        self.preview_dirty_tonemap = true;
                                    } else if ev_resp.changed() {
                                        self.preview_dirty_tonemap = true;
                                    }

                                    ui.label(RichText::new("|").color(BORDER_SLATE));

                                    let prev_sg = self.scene_gamut;
                                    let sg_combo = egui::ComboBox::from_id_salt("vp_scene_gamut")
                                        .selected_text(self.scene_gamut.label())
                                        .width(86.0)
                                        .show_ui(ui, |ui| {
                                            for sg in SceneGamut::ALL {
                                                ui.selectable_value(
                                                    &mut self.scene_gamut,
                                                    sg,
                                                    sg.label(),
                                                );
                                            }
                                        });
                                    sg_combo.response.on_hover_text(
                                        "Scene Working Gamut (Linear sRGB / Rec.709, ACEScg AP1, or Rec.2020).\nDefines the linear chromaticity primaries of your 32-bit scene data before converting to the Display Gamut.",
                                    );
                                    if self.scene_gamut != prev_sg {
                                        self.preview_dirty_tonemap = true;
                                        self.inspect_dirty = true;
                                    }

                                    ui.label(RichText::new(">").size(11.0).color(TEXT_MUTED));

                                    let prev_tm = self.tonemap;
                                    let tm_combo = egui::ComboBox::from_id_salt("vp_tm")
                                        .selected_text(self.tonemap.label())
                                        .width(96.0)
                                        .show_ui(ui, |ui| {
                                            for m in ToneMapMode::ALL {
                                                ui.selectable_value(&mut self.tonemap, m, m.label());
                                            }
                                        });
                                    tm_combo.response.on_hover_text(
                                        "Display Gamut & View Transform:\n• sRGB (2.2): IEC 61966-2-1 display curve\n• Display P3: Wide-gamut P3 matrix + 2.2 curve\n• Linear (1.0): Raw un-encoded linear clamp\n• ACES Filmic / Reinhard: HDR highlight roll-off\nDoes not alter 32-bit EXR/HDR exports.",
                                    );
                                    if self.tonemap != prev_tm {
                                        self.preview_dirty_tonemap = true;
                                        self.inspect_dirty = true;
                                    }

                                    ui.label(RichText::new("|").color(BORDER_SLATE));

                                    ui.label(RichText::new("Seams").size(12.0))
                                        .on_hover_text("Overlay 1px cyan min-cut seam boundaries between contributing frames.");
                                    if toggle_switch(ui, &mut self.show_seams)
                                        .on_hover_text("Toggle 1px cyan seam boundary overlay.")
                                        .changed()
                                    {
                                        self.preview_dirty_tonemap = true;
                                    }

                                    ui.label(RichText::new("|").color(BORDER_SLATE));

                                    let prev_ov = self.hdr_overlay_mode;
                                    let ov_lbl = match self.hdr_overlay_mode {
                                        1 => "False-Color",
                                        2 => "Zebra",
                                        _ => "HDR: Off",
                                    };
                                    egui::ComboBox::from_id_salt("vp_hdr_ov")
                                        .selected_text(ov_lbl)
                                        .width(86.0)
                                        .show_ui(ui, |ui| {
                                            ui.selectable_value(&mut self.hdr_overlay_mode, 0, "HDR: Off");
                                            ui.selectable_value(&mut self.hdr_overlay_mode, 1, "False-Color EV");
                                            ui.selectable_value(&mut self.hdr_overlay_mode, 2, "Clipping Zebra");
                                        })
                                        .response
                                        .on_hover_text("GPU HDR Analysis Overlay:\n• False-Color EV: Exposure-stop heatmap (magenta = unclipped >+8 EV sun peak)\n• Clipping Zebra: Red >1.0 SDR white, Magenta >16.0 HDR sun, Blue = empty");
                                    if self.hdr_overlay_mode != prev_ov {
                                        self.preview_dirty_tonemap = true;
                                    }

                                    if self.vfx_mode {
                                        ui.label(RichText::new("|").color(BORDER_SLATE));
                                        let ld_btn = egui::Button::new(
                                            RichText::new("Lookdev")
                                                .size(11.5)
                                                .strong()
                                                .color(if self.lookdev_open {
                                                    Color32::from_rgb(16, 20, 26)
                                                } else {
                                                    ACCENT_CYAN
                                                }),
                                        )
                                        .fill(if self.lookdev_open { ACCENT_CYAN } else { BG_ELEVATED })
                                        .stroke(Stroke::new(1.0_f32, ACCENT_CYAN))
                                        .corner_radius(CornerRadius::same(5));
                                        if ui
                                            .add_enabled(self.preview_linear.is_some(), ld_btn)
                                            .on_hover_text("Toggle live 3D VFX Lookdev Spheres (Chrome, 18% Matte Gray, Brushed Metal) lit by your 32-bit HDRI.")
                                            .clicked()
                                        {
                                            self.lookdev_open = !self.lookdev_open;
                                            self.lookdev_dirty = true;
                                        }
                                    }
                                });
                            });
                    });
            });
    }

}

impl eframe::App for RustORamaApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_worker(ctx);

        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if !dropped.is_empty() && !self.busy {
            self.load_images(dropped, !self.focus_mode);
        }

        self.ui_top_bar(ctx);
        self.ui_bottom_filmstrip(ctx);
        self.ui_right_inspector(ctx);
        self.ui_center_viewport(ctx);
        self.ui_fullres_inspector_window(ctx);
        self.ui_pole_patch_window(ctx);
        self.ui_control_point_window(ctx);
        self.ui_lookdev_window(ctx);

        // Automated multi-frame live GUI start-to-finish walkthrough recorder (`--record-demo <dir>`)
        // Captures 1,440 frames @ true 24 fps = 60.0s of buttery-smooth, one-feature-at-a-time footage
        // (uses real 6x10MP Boat Demo for stitching/editing + real CC0 32-bit 360° EXR HDRI for VFX!).
        if let Some(ref out_dir) = self.record_demo_dir.clone() {
            const TOTAL_FRAMES: usize = 1440;
            let captured = ctx.input(|i| {
                i.events.iter().find_map(|e| {
                    if let egui::Event::Screenshot { image, .. } = e {
                        Some(image.clone())
                    } else {
                        None
                    }
                })
            });
            if let Some(color_img) = captured {
                let _ = std::fs::create_dir_all(out_dir);
                let w = color_img.width() as u32;
                let h = color_img.height() as u32;
                let raw: Vec<u8> = color_img.pixels.iter().flat_map(|c| c.to_array()).collect();
                if let Some(rgba_img) = image::RgbaImage::from_raw(w, h, raw) {
                    let fname = out_dir.join(format!("frame_{:04}.png", self.record_frame_idx));
                    let _ = rgba_img.save(fname);
                }
                self.record_frame_idx += 1;
                self.record_waiting_shot = false;
                if self.record_frame_idx >= TOTAL_FRAMES {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    return;
                }

                // Smooth easing helper
                let smooth = |x: f32| -> f32 {
                    let t = x.clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                };

                let f = self.record_frame_idx;
                if f < 96 {
                    // Ch 1 (0..4.0s): Step 1 — Ingest tab (Bracketing, Lens, RAW Denoise, Filmstrip)
                    self.active_tab = WorkspaceTab::Ingest;
                    self.vfx_mode = false;
                    self.show_seams = false;
                    if f == 1 {
                        self.preview_dirty_tonemap = true;
                    }
                } else if f < 216 {
                    // Ch 2 (4.0..9.0s): Full-Res Source Frame Inspector (silky 24fps zoom & EV scrub)
                    if f == 96 {
                        let _ = self.worker.tx.send(WorkerCmd::LoadFullResFrame { view_idx: 2 });
                    }
                    let t = (f - 96) as f32 / 119.0;
                    self.inspect_zoom = 1.0 + 1.5 * (smooth(t) * std::f32::consts::PI).sin();
                    self.inspect_ev = (t * std::f32::consts::TAU).sin() * 0.85;
                    self.inspect_dirty = true;
                } else if f < 312 {
                    // Ch 3 (9.0..13.0s): Step 2 — Auto-Align, Bundle Adjustment & Horizon Crosshair
                    self.inspect_open = false;
                    self.active_tab = WorkspaceTab::Align;
                    self.horizon_drag_mode = f >= 252;
                } else if f < 408 {
                    // Ch 4 (13.0..17.0s): Click-to-highlight individual source frames on canvas
                    self.horizon_drag_mode = false;
                    self.active_tab = WorkspaceTab::Seams;
                    self.show_seams = true;
                    let sel = match (f - 312) / 32 {
                        0 => Some(0),
                        1 => Some(2),
                        _ => Some(4),
                    };
                    if self.selected_frame != sel {
                        self.selected_frame = sel;
                        self.preview_dirty_tonemap = true;
                    }
                } else if f < 528 {
                    // Ch 5 (17.0..22.0s): Step 3 — Blend: Live 24fps GPU 32-bit EV scrub & Gamut switch
                    if self.selected_frame.is_some() {
                        self.selected_frame = None;
                        self.preview_dirty_tonemap = true;
                    }
                    if f < 480 {
                        let t = (f - 408) as f32 / 72.0;
                        self.exposure_ev = (t * std::f32::consts::TAU).sin() * 1.45;
                        self.preview_dirty_tonemap = true;
                    } else {
                        self.exposure_ev = 0.0;
                        let mode = match (f - 480) / 16 {
                            0 => ToneMapMode::LinearClamp,
                            1 => ToneMapMode::AcesFilmic,
                            _ => ToneMapMode::Srgb,
                        };
                        if self.tonemap != mode {
                            self.tonemap = mode;
                            self.preview_dirty_tonemap = true;
                        }
                    }
                } else if f < 636 {
                    // Ch 6 (22.0..26.5s): Interactive Manual Crop (buttery 24fps handle drag)
                    self.tonemap = ToneMapMode::Srgb;
                    self.crop_fill_mode = CropFillMode::Manual;
                    let t = (f - 528) as f32 / 107.0;
                    let inset = 0.03 + 0.14 * (smooth(t) * std::f32::consts::PI).sin();
                    self.manual_crop_uv = [inset, inset * 0.72, 1.0 - inset, 1.0 - inset * 0.72];
                } else if f < 804 {
                    // Ch 7 (26.5..33.5s): Guided Generative Fill — smooth brush paint + REAL live result!
                    self.crop_fill_mode = CropFillMode::AutoCrop;
                    self.manual_crop_uv = [0.0, 0.0, 1.0, 1.0];
                    if f < 684 {
                        self.brush_tool = ViewportBrushTool::GenFillSample;
                        if let Some(ref lin) = self.preview_linear {
                            let w = lin.width as usize;
                            let h = lin.height as usize;
                            if self.genfill_sample_mask.len() == w * h && self.genfill_target_mask.len() == w * h {
                                if f == 636 {
                                    self.genfill_sample_mask.fill(0);
                                    self.genfill_target_mask.fill(0);
                                }
                                // Smooth circular Red sample dab gliding across blue sky
                                let t = (f - 636) as f32 / 47.0;
                                let cx = (0.18 + 0.56 * smooth(t)) * w as f32;
                                let cy = 0.22 * h as f32;
                                let r = (h as f32 * 0.075).max(12.0);
                                let y0 = (cy - r).max(0.0) as usize;
                                let y1 = (cy + r).min((h - 1) as f32) as usize;
                                let x0 = (cx - r).max(0.0) as usize;
                                let x1 = (cx + r).min((w - 1) as f32) as usize;
                                for py in y0..=y1 {
                                    for px in x0..=x1 {
                                        if ((px as f32 - cx).hypot(py as f32 - cy)) <= r {
                                            self.genfill_sample_mask[py * w + px] = 220;
                                        }
                                    }
                                }
                                self.preview_dirty_tonemap = true;
                            }
                        }
                    } else if f < 732 {
                        self.brush_tool = ViewportBrushTool::GenFillTarget;
                        if let Some(ref lin) = self.preview_linear {
                            let w = lin.width as usize;
                            let h = lin.height as usize;
                            if self.genfill_target_mask.len() == w * h {
                                // Smooth circular Green fill dab gliding across top black sky margin
                                let t = (f - 684) as f32 / 47.0;
                                let cx = (0.18 + 0.56 * smooth(t)) * w as f32;
                                let cy = 0.065 * h as f32;
                                let r = (h as f32 * 0.065).max(10.0);
                                let y0 = (cy - r).max(0.0) as usize;
                                let y1 = (cy + r).min((h - 1) as f32) as usize;
                                let x0 = (cx - r).max(0.0) as usize;
                                let x1 = (cx + r).min((w - 1) as f32) as usize;
                                for py in y0..=y1 {
                                    for px in x0..=x1 {
                                        if ((px as f32 - cx).hypot(py as f32 - cy)) <= r {
                                            self.genfill_target_mask[py * w + px] = 220;
                                        }
                                    }
                                }
                                self.preview_dirty_tonemap = true;
                            }
                        }
                    } else if f == 732 {
                        // ACTUALLY RUN multi-scale Pyramid PatchMatch Gen Fill and display the real result!
                        self.brush_tool = ViewportBrushTool::None;
                        if let Some(ref mut lin) = self.preview_linear {
                            stitch_engine::apply_guided_gen_fill_ex(
                                lin,
                                &self.genfill_sample_mask,
                                &self.genfill_target_mask,
                                false,
                                None,
                                |_, _| {},
                            );
                            self.preview_linear_gen = self.preview_linear_gen.wrapping_add(1);
                        }
                        self.genfill_sample_mask.fill(0);
                        self.genfill_target_mask.fill(0);
                        self.preview_dirty_tonemap = true;
                    }
                } else if f < 900 {
                    // Ch 8 (33.5..37.5s): Step 4 — Render tab (16K/30K Presets & Batch Queue)
                    self.active_tab = WorkspaceTab::Render;
                    self.show_seams = false;
                    if f == 804 {
                        self.preview_dirty_tonemap = true;
                    }
                } else if f < 1008 {
                    // Ch 9 (37.5..42.0s): Load REAL CC0 32-bit 360° EXR HDRI -> GPU False-Color EV & 360° Look!
                    if f == 900 {
                        let hdri_path = PathBuf::from(r"D:\RustORamaGUI\Carbon\test_data\polyhaven_sky_2k.exr");
                        if let Ok(hdri) = stitch_io::load_linear_image(&hdri_path) {
                            self.vfx_sun_analysis = Some(stitch_engine::vfx::analyze_sun_and_hdri(&hdri));
                            let n = (hdri.width * hdri.height) as usize;
                            self.genfill_sample_mask = vec![0u8; n];
                            self.genfill_target_mask = vec![0u8; n];
                            self.preview_seam_mask.clear();
                            self.preview_label_grid.clear();
                            self.preview_linear = Some(hdri);
                            self.preview_linear_gen = self.preview_linear_gen.wrapping_add(1);
                            self.exposure_ev = -1.2; // Balanced sky exposure for bright 32-bit sun HDRI
                            self.vfx_mode = true;
                            self.active_tab = WorkspaceTab::Seams;
                        }
                    }
                    if f < 954 {
                        self.hdr_overlay_mode = if f < 928 { 1 } else { 2 };
                        self.preview_dirty_tonemap = true;
                    } else {
                        self.hdr_overlay_mode = 0;
                        if f == 954 {
                            self.preview_dirty_tonemap = true;
                        }
                        self.look360_mode = true;
                        let t = (f - 954) as f32 / 53.0;
                        self.look360_yaw = -1.2 + smooth(t) * 2.4;
                        self.look360_pitch = -0.15 + (t * std::f32::consts::PI).sin() * 0.25;
                        self.look360_dirty = true;
                    }
                } else if f < 1176 {
                    // Ch 10 (42.0..49.0s): VFX Tab — Live 3D PBR Stage lit by REAL 360° 32-bit EXR HDRI!
                    self.look360_mode = false;
                    self.active_tab = WorkspaceTab::Vfx;
                    let t = (f - 1008) as f32 / 167.0;
                    self.vfx_stage_params.material_mode =
                        stitch_engine::mesh_viewer::LookdevMaterialMode::Textured;
                    self.vfx_stage_params.cam_yaw_rad = 0.2 + t * std::f32::consts::TAU * 0.85;
                    self.vfx_stage_params.cam_pitch_rad = 0.12 + (t * std::f32::consts::PI).sin() * 0.22;
                    self.vfx_stage_params.roughness =
                        0.04 + 0.78 * (0.5 - 0.5 * (t * std::f32::consts::TAU).cos());
                    self.vfx_stage_params.metalness = 0.10 + 0.85 * smooth(t);
                    self.vfx_stage_dirty = true;
                } else if f < 1320 {
                    // Ch 11 (49.0..55.0s): VFX Material Overrides — 18% Matte Gray -> Chrome Mirror (360° HDRI spin!)
                    if f < 1248 {
                        let t = (f - 1176) as f32 / 71.0;
                        self.vfx_stage_params.material_mode =
                            stitch_engine::mesh_viewer::LookdevMaterialMode::MatteGray18;
                        self.vfx_stage_params.cam_yaw_rad += 0.025;
                        self.vfx_stage_params.env_yaw_rad = smooth(t) * std::f32::consts::PI;
                    } else {
                        let t = (f - 1248) as f32 / 71.0;
                        self.vfx_stage_params.material_mode =
                            stitch_engine::mesh_viewer::LookdevMaterialMode::ChromeMirror;
                        self.vfx_stage_params.env_yaw_rad =
                            std::f32::consts::PI + smooth(t) * std::f32::consts::TAU;
                        self.vfx_stage_params.cam_yaw_rad += 0.018;
                    }
                    self.vfx_stage_dirty = true;
                } else {
                    // Ch 12 (55.0..60.0s): Lookdev Sphere + Live 3-Ball Popout + Macbeth CCM & USD/Blender Rigs
                    if f == 1320 {
                        self.vfx_mesh_preset =
                            stitch_engine::mesh_viewer::LookdevMeshPreset::LookdevSphere;
                        self.vfx_mesh =
                            stitch_engine::mesh_viewer::LookdevMesh::procedural_sphere();
                        self.vfx_stage_params.material_mode =
                            stitch_engine::mesh_viewer::LookdevMaterialMode::ChromeMirror;
                        self.lookdev_open = true;
                    }
                    self.lookdev_yaw_rad += 0.035;
                    self.lookdev_dirty = true;
                    self.vfx_stage_params.env_yaw_rad += 0.030;
                    self.vfx_stage_dirty = true;
                }
                self.record_settle_ticks = 0;
                ctx.request_repaint();
            } else if !self.busy && self.preview_texture.is_some() && !self.record_waiting_shot {
                if self.record_settle_ticks == 0 {
                    self.record_waiting_shot = true;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
                } else {
                    self.record_settle_ticks -= 1;
                    ctx.request_repaint();
                }
            }
        }

        // Automated smooth 24fps Focus Stacking step-by-step tutorial recorder (`--record-focus-demo <out_dir>`)
        // Captures 720 live frames (30.0s at 24 fps):
        //   0..60    (0.0..2.5s):  Step 1 — Start in Simple pano mode, then switch top-right toggle to Focus mode
        //   60..216  (2.5..9.0s):  Step 2 — Sweep through all loaded real macro focus-bracketed source frames
        //   216..312 (9.0..13.0s): Step 3 — Choose Merge Method (Pyramid/Hybrid/Weighted/DepthMap) & settings
        //   312..444 (13.0..18.5s): Step 4 — Run Focus Stack live + Before/After comparison vs single frame
        //   444..600 (18.5..25.0s): Step 5 — Silky 24fps 2.35x zoom & pan across Near -> Mid -> Far detail
        //   600..720 (25.0..30.0s): Step 6 — Focus Depth Map + Alignment QA & 1-click PNG/TIFF/EXR Export
        if let Some(ref out_dir) = self.record_focus_demo_dir.clone() {
            const FOCUS_TOTAL_FRAMES: usize = 720;
            let captured = ctx.input(|i| {
                i.events.iter().find_map(|e| {
                    if let egui::Event::Screenshot { image, .. } = e {
                        Some(image.clone())
                    } else {
                        None
                    }
                })
            });
            if let Some(color_img) = captured {
                let _ = std::fs::create_dir_all(out_dir);
                let w = color_img.width() as u32;
                let h = color_img.height() as u32;
                let raw: Vec<u8> = color_img.pixels.iter().flat_map(|c| c.to_array()).collect();
                if let Some(rgba_img) = image::RgbaImage::from_raw(w, h, raw) {
                    let fname = out_dir.join(format!("frame_{:04}.png", self.record_frame_idx));
                    let _ = rgba_img.save(fname);
                }
                self.record_frame_idx += 1;
                self.record_waiting_shot = false;
                if self.record_frame_idx >= FOCUS_TOTAL_FRAMES {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    return;
                }

                let smooth = |x: f32| -> f32 {
                    let t = x.clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                };
                let f = self.record_frame_idx;
                self.vfx_mode = false;
                self.show_seams = false;

                if f < 60 {
                    // Step 1: Start in Simple mode (f < 28), then click over to Focus mode!
                    self.focus_mode = f >= 28;
                    if f == 1 {
                        self.selected_frame = Some(0);
                    }
                } else if f < 216 {
                    // Step 2: Sweep through all focus-bracketed source shots
                    self.focus_mode = true;
                    let n_src = self.focus_demo_sources.len().max(1);
                    let idx = (((f - 60) * n_src) / 156).min(n_src - 1);
                    if self.selected_frame != Some(idx) {
                        self.selected_frame = Some(idx);
                        if let Some(src) = self.focus_demo_sources.get(idx) {
                            self.preview_linear = Some(src.clone());
                            self.preview_linear_gen = self.preview_linear_gen.wrapping_add(1);
                            self.preview_dirty_tonemap = true;
                        }
                        self.status_msg = format!(
                            "Source Focus Plane {}/{n_src} — shallow optical depth of field",
                            idx + 1
                        );
                    }
                } else if f < 312 {
                    // Step 3: Showcase the 4 selectable Focus Merge Methods + settings
                    self.focus_mode = true;
                    let m = match (f - 216) / 24 {
                        0 => stitch_io::focus_stack::FocusMergeMethod::Pyramid,
                        1 => stitch_io::focus_stack::FocusMergeMethod::Hybrid,
                        2 => stitch_io::focus_stack::FocusMergeMethod::Weighted,
                        _ => stitch_io::focus_stack::FocusMergeMethod::Pyramid,
                    };
                    self.focus_opts.method = m;
                    self.status_msg = format!("Merge Method: {}", m.label());
                } else if f < 444 {
                    // Step 4: Run focus stack live on frame 312, then Before/After comparison!
                    self.focus_mode = true;
                    if f == 312 {
                        self.focus_opts.method = stitch_io::focus_stack::FocusMergeMethod::Pyramid;
                        if let Ok(res) = stitch_io::focus_stack::merge_focus_stack_with_options(
                            &self.focus_demo_sources,
                            &self.focus_opts,
                            |_, _| {},
                        ) {
                            let max_b = res
                                .alignments
                                .iter()
                                .map(|(s, _, _)| (s - 1.0).abs() * 100.0)
                                .fold(0.0_f32, f32::max);
                            self.focus_depth_map = res.depth_map;
                            self.focus_frame_count = self.focus_demo_sources.len();
                            self.focus_alignments = res.alignments;
                            self.focus_confidences = res.confidences;
                            self.focus_demo_merged = Some(res.image.clone());
                            self.preview_linear = Some(res.image);
                            self.preview_linear_gen = self.preview_linear_gen.wrapping_add(1);
                            self.selected_frame = None;
                            self.show_focus_map = false;
                            self.preview_dirty_tonemap = true;
                            self.status_msg = format!(
                                "Focus Stack Fused ({} planes · max focus-breathing shift {:.2}%)",
                                self.focus_frame_count, max_b
                            );
                        }
                    } else if f == 378 {
                        // Brief before-flash: single middle frame
                        if let Some(mid) = self.focus_demo_sources.get(self.focus_demo_sources.len() / 2) {
                            self.preview_linear = Some(mid.clone());
                            self.preview_linear_gen = self.preview_linear_gen.wrapping_add(1);
                            self.selected_frame = Some(self.focus_demo_sources.len() / 2);
                            self.preview_dirty_tonemap = true;
                            self.status_msg = "Before: Single Frame (Near & Far Blurred)".into();
                        }
                    } else if f == 410 {
                        // Back to fused front-to-back sharp stack
                        if let Some(ref merged) = self.focus_demo_merged {
                            self.preview_linear = Some(merged.clone());
                            self.preview_linear_gen = self.preview_linear_gen.wrapping_add(1);
                            self.selected_frame = None;
                            self.preview_dirty_tonemap = true;
                            self.status_msg = "After: Focus Stacked — Tack-Sharp Front to Back".into();
                        }
                    }
                } else if f < 600 {
                    // Step 5: Silky 24fps zoom-in (1.0 -> 2.35x) & pan across Near -> Mid -> Far planes!
                    self.focus_mode = true;
                    let t = (f - 444) as f32 / 155.0;
                    if t < 0.18 {
                        let u = smooth(t / 0.18);
                        self.zoom = 1.0 + u * 1.35;
                        self.pan = Vec2::new(-300.0 * u, 95.0 * u);
                    } else if t < 0.82 {
                        let u = smooth((t - 0.18) / 0.64);
                        self.zoom = 2.35;
                        self.pan = Vec2::new(-300.0 + u * 600.0, 95.0 - u * 190.0);
                    } else {
                        let u = smooth((t - 0.82) / 0.18);
                        self.zoom = 2.35 - u * 1.35;
                        self.pan = Vec2::new(300.0 * (1.0 - u), -95.0 * (1.0 - u));
                    }
                } else {
                    // Step 6: Color-coded Focus Depth Map reveal (600..666), then clean final stack ready for Export (666..720)
                    self.focus_mode = true;
                    self.zoom = 1.0;
                    self.pan = Vec2::ZERO;
                    let want_map = f < 666;
                    if self.show_focus_map != want_map {
                        self.show_focus_map = want_map;
                        self.preview_dirty_tonemap = true;
                        self.status_msg = if want_map {
                            "Focus Depth Map — Cyan (Near) · Gold (Mid) · Magenta (Far)".into()
                        } else {
                            "Ready to Export: Save PNG, 16-bit TIFF, or 32-bit Linear EXR".into()
                        };
                    }
                }
                self.record_settle_ticks = 0;
                ctx.request_repaint();
            } else if !self.busy
                && !self.frames.is_empty()
                && self.preview_texture.is_some()
                && !self.record_waiting_shot
            {
                if self.record_settle_ticks == 0 {
                    self.record_waiting_shot = true;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
                } else {
                    self.record_settle_ticks -= 1;
                    ctx.request_repaint();
                }
            }
        }

        // Automated framebuffer screenshot capture once preview is rendered
        if let Some(ref out_path) = self.screenshot_path.clone() {
            let captured = ctx.input(|i| {
                i.events.iter().find_map(|e| {
                    if let egui::Event::Screenshot { image, .. } = e {
                        Some(image.clone())
                    } else {
                        None
                    }
                })
            });
            if let Some(color_img) = captured {
                let w = color_img.width() as u32;
                let h = color_img.height() as u32;
                let raw: Vec<u8> = color_img.pixels.iter().flat_map(|c| c.to_array()).collect();
                if let Some(rgba_img) = image::RgbaImage::from_raw(w, h, raw) {
                    let _ = rgba_img.save(out_path);
                }
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            } else if !self.busy && self.preview_texture.is_some() && !self.screenshot_requested {
                if self.screenshot_countdown == 0 {
                    self.screenshot_requested = true;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
                } else {
                    self.screenshot_countdown -= 1;
                    ctx.request_repaint();
                }
            }
        }
    }
}

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut startup_paths = Vec::new();
    let mut startup_project = None;
    let mut screenshot_path = None;
    let mut record_demo_dir = None;
    let mut record_focus_demo_dir = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--demo" => {
                startup_paths.extend(find_boat_demo_paths());
            }
            "--project" => {
                if i + 1 < args.len() {
                    startup_project = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "--screenshot" => {
                if i + 1 < args.len() {
                    screenshot_path = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "--record-demo" => {
                if i + 1 < args.len() {
                    record_demo_dir = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "--record-focus-demo" => {
                if i + 1 < args.len() {
                    record_focus_demo_dir = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            other => startup_paths.push(PathBuf::from(other)),
        }
        i += 1;
    }

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Rust'o'rama — GPU Panorama & 32-bit HDRI Studio")
        .with_inner_size([1480.0, 900.0])
        .with_min_inner_size([1024.0, 680.0]);
    if let Some(icon) = load_app_icon() {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "RustORamaGUI",
        options,
        Box::new(move |cc| {
            Ok(Box::new(RustORamaApp::new(
                cc,
                startup_paths,
                startup_project,
                screenshot_path,
                record_demo_dir,
                record_focus_demo_dir,
            )))
        }),
    )
}
