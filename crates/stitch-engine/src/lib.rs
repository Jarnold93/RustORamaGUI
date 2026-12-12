//! Unified Carbon GPU Panorama & 32-bit HDRI Stitching Engine.
//! Shared by both `stitch-cli` and `stitch-gui`.

pub mod mesh_viewer;
pub mod vfx;
pub mod webview;

use anyhow::{Context, Result, bail, ensure};
use nalgebra::{Rotation3, UnitQuaternion, Vector2, Vector3};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use stitch_core::bundle_adjust::{IntrinsicLockMask, SolverConfig};
use stitch_core::features::{FeatureConfig, Keypoint, detect_and_describe, match_descriptors};
use stitch_core::model::{
    CameraIntrinsics, ControlPoint, ControlPointKind, ImagePose, OutputProjection, OutputSpec,
    PanoramaView, SourceBracket, StitchProject,
};
use stitch_core::ransac::{
    PairwiseRotation, estimate_relative_rotation_ransac, initialize_global_poses_mst,
};
use stitch_core::seam::{
    CoarseWarpedView, MASK_CLIPPED_LOWER_BOUND, MASK_VALID, NO_VIEW, SeamConfig,
    compute_multiview_seams,
};
use stitch_gpu::{
    GpuContext, InverseWarpPipeline, PyramidBlendParams, TilePyramidBlender, WarpUniformsGpu,
};
use stitch_io::{
    ExifMetadata, LinearImage, estimate_focal_px, focus_stack::merge_focus_stack_linear,
    load_linear_image, merge_exposure_fusion, merge_hdr_brackets, read_exif,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BracketMode {
    #[default]
    HdrLinear,
    ExposureFusion,
    FocusStack,
}

impl BracketMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::HdrLinear => "32-bit HDR Merge",
            Self::ExposureFusion => "Exposure Fusion (Mertens)",
            Self::FocusStack => "Focus Stack (Depth-of-Field)",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ViewAsset {
    pub label: String,
    pub paths: Vec<PathBuf>,
    pub exif: ExifMetadata,
    pub image: LinearImage,
    pub thumb_dims: (u32, u32),
    pub thumb_rgba8: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct AlignOptions {
    pub optimize_distortion: bool,
    pub optimize_principal: bool,
    pub prune_threshold_px: f64,
    pub lowe_ratio: f32,
}

impl Default for AlignOptions {
    fn default() -> Self {
        Self {
            optimize_distortion: true,
            optimize_principal: false,
            prune_threshold_px: 5.0,
            lowe_ratio: 0.78,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AlignSummary {
    pub total_keypoints: usize,
    pub verified_pairs: usize,
    pub inlier_control_points: usize,
    pub connected_views: usize,
    pub stage1_rms_px: f64,
    pub final_rms_px: f64,
    pub solved_focal_px: f64,
    pub solved_radial_abc: [f64; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CropFillMode {
    #[default]
    AutoCrop,
    FullCanvas,
    Manual,
    AutoCropGenFill,
}

impl CropFillMode {
    pub const ALL: [CropFillMode; 3] = [
        CropFillMode::AutoCrop,
        CropFillMode::FullCanvas,
        CropFillMode::Manual,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::AutoCrop => "Auto-Crop",
            Self::FullCanvas => "Full 2:1 Canvas",
            Self::Manual => "Manual Canvas",
            Self::AutoCropGenFill => "Auto-Crop + Gen Fill",
        }
    }
}

#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub width: u32,
    pub height: u32,
    pub projection: OutputProjection,
    pub fov_deg: [f64; 2],
    pub tile_size: u32,
    pub pyramid_levels: usize,
    pub bright_source_start: f32,
    pub bright_source_full: f32,
    pub crop_valid: bool,
    pub crop_fill_mode: CropFillMode,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            width: 4096,
            height: 2048,
            projection: OutputProjection::Equirectangular,
            fov_deg: [360.0, 180.0],
            tile_size: 1024,
            pyramid_levels: 5,
            bright_source_start: 16.0,
            bright_source_full: 64.0,
            crop_valid: false,
            crop_fill_mode: CropFillMode::FullCanvas,
        }
    }
}

/// Complete live stitching session holding linear views, solved project, coarse seams, and GPU context.
pub struct StitchSession {
    pub assets: Vec<ViewAsset>,
    pub project: StitchProject,
    pub align_summary: Option<AlignSummary>,
    pub seam_dims: (usize, usize),
    pub seam_labels: Vec<u16>,
    pub gpu: GpuContext,
    pub warp_pipe: InverseWarpPipeline,
}

impl StitchSession {
    /// Loads images (optionally grouping consecutive `brackets_per_view` shots into merged 32-bit HDR views)
    /// and initializes the headless wgpu GPU context.
    pub fn from_images(
        paths: &[PathBuf],
        brackets_per_view: usize,
        focal_override: Option<f64>,
        on_progress: impl FnMut(f32, &str),
    ) -> Result<Self> {
        Self::from_images_with_mode(
            paths,
            brackets_per_view,
            BracketMode::HdrLinear,
            focal_override,
            on_progress,
        )
    }

    /// Loads images with explicit `BracketMode` (`HdrLinear` or `ExposureFusion`).
    pub fn from_images_with_mode(
        paths: &[PathBuf],
        brackets_per_view: usize,
        bracket_mode: BracketMode,
        focal_override: Option<f64>,
        mut on_progress: impl FnMut(f32, &str),
    ) -> Result<Self> {
        ensure!(!paths.is_empty(), "No input images provided");
        let bpv = brackets_per_view.max(1);

        // Guard against accidentally running multi-bracket HDR merge on non-bracketed images
        // (which would merge different camera angles with identical exposure into garbled white tiles).
        // Skip this check in FocusStack mode, where frames intentionally share identical exposure!
        if bpv > 1 && bracket_mode != BracketMode::FocusStack {
            let mut groups_with_exif = 0usize;
            let mut bracketed_groups = 0usize;
            for group in paths.chunks(bpv) {
                if group.len() < 2 {
                    continue;
                }
                let mut evs = Vec::with_capacity(group.len());
                for p in group {
                    let meta = read_exif(p);
                    if let Some(t) = meta.exposure_time_s
                        && t > 0.0
                    {
                        let ev = match (meta.f_number, meta.iso) {
                            (Some(f), Some(iso)) if f > 0.0 && iso > 0.0 => {
                                t * (iso / 100.0) / (f * f)
                            }
                            _ => t,
                        };
                        evs.push(ev);
                    }
                }
                if evs.len() == group.len() {
                    groups_with_exif += 1;
                    let min_ev = evs.iter().copied().fold(f64::INFINITY, f64::min);
                    let max_ev = evs.iter().copied().fold(0.0_f64, f64::max);
                    // Real HDR brackets span at least ~0.85 EV (>= 1.8x exposure ratio) consistently across views
                    if min_ev > 0.0 && (max_ev / min_ev) >= 1.80 {
                        bracketed_groups += 1;
                    }
                }
            }
            if groups_with_exif > 0 && bracketed_groups * 5 < groups_with_exif * 4 {
                bail!(
                    "Warning: These {} images do not appear to be {bpv}-bracket HDR exposures (only {bracketed_groups}/{groups_with_exif} groups have >= 0.85 EV exposure spread). Set Brackets/View to 1 on the Ingest tab and load again.",
                    paths.len()
                );
            }
        }

        ensure!(
            paths.len() % bpv == 0,
            "Input count ({}) must be divisible by Brackets/View ({bpv}). Check your bracket count on the Ingest tab.",
            paths.len()
        );

        on_progress(0.05, "Initializing GPU compute device...");
        let gpu = GpuContext::new_blocking()?;
        let warp_pipe = InverseWarpPipeline::new(&gpu.device);

        let num_views = paths.len() / bpv;
        on_progress(0.15, &format!("Loading {} view(s) ({} files)...", num_views, paths.len()));

        let groups: Vec<&[PathBuf]> = paths.chunks_exact(bpv).collect();
        let assets: Vec<ViewAsset> = groups
            .par_iter()
            .map(|group| -> Result<ViewAsset> {
                let first_meta = read_exif(&group[0]);
                let label = group[0]
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("view")
                    .to_string();

                let image = if group.len() == 1 {
                    load_linear_image(&group[0])?
                } else if bracket_mode == BracketMode::FocusStack {
                    let imgs: Vec<LinearImage> = group
                        .iter()
                        .map(|p| load_linear_image(p))
                        .collect::<Result<Vec<_>>>()?;
                    merge_focus_stack_linear(&imgs, |_, _| {})?.image
                } else if bracket_mode == BracketMode::ExposureFusion {
                    let imgs: Vec<LinearImage> = group
                        .iter()
                        .map(|p| load_linear_image(p))
                        .collect::<Result<Vec<_>>>()?;
                    merge_exposure_fusion(&imgs)?
                } else {
                    let mut bracket_data = Vec::with_capacity(group.len());
                    for (bi, p) in group.iter().enumerate() {
                        let meta = read_exif(p);
                        let img = load_linear_image(p)?;
                        let ev_scale = match (meta.exposure_time_s, meta.f_number, meta.iso) {
                            (Some(t), Some(f), Some(iso)) if t > 0.0 && f > 0.0 && iso > 0.0 => {
                                t * (iso / 100.0) / (f * f)
                            }
                            (Some(t), _, _) if t > 0.0 => t,
                            _ => 4.0_f64.powi(bi as i32 - (group.len() as i32 / 2)),
                        };
                        bracket_data.push((img, ev_scale));
                    }
                    merge_hdr_brackets(&bracket_data)?
                };

                let (tw, th, thumb_rgba8) = image.to_thumbnail_rgba8(240, 150);
                Ok(ViewAsset {
                    label,
                    paths: group.to_vec(),
                    exif: first_meta,
                    image,
                    thumb_dims: (tw, th),
                    thumb_rgba8,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let mut lenses = BTreeMap::<u32, CameraIntrinsics>::new();
        let mut dim_to_lens_id = BTreeMap::<([u32; 2], u32), u32>::new();
        let mut views = Vec::with_capacity(assets.len());

        for (i, asset) in assets.iter().enumerate() {
            let dims = [asset.image.width, asset.image.height];
            let focal_bucket = if focal_override.is_some() {
                0
            } else {
                asset
                    .exif
                    .focal_length_mm
                    .map(|f| (f * 2.0).round() as u32)
                    .unwrap_or(0)
            };
            let lid = *dim_to_lens_id.entry((dims, focal_bucket)).or_insert_with(|| {
                let new_id = lenses.len() as u32;
                let f_px = focal_override
                    .unwrap_or_else(|| estimate_focal_px(&asset.exif, dims[0], dims[1]));
                lenses.insert(new_id, CameraIntrinsics::rectilinear(dims[0], dims[1], f_px));
                new_id
            });

            let brackets = asset
                .paths
                .iter()
                .map(|p| {
                    let m = read_exif(p);
                    SourceBracket {
                        path: p.clone(),
                        shutter_seconds: m.exposure_time_s.unwrap_or(1.0),
                        f_number: m.f_number.unwrap_or(1.0),
                        iso: m.iso.unwrap_or(100.0),
                    }
                })
                .collect();

            views.push(PanoramaView {
                id: i as u32,
                lens_id: lid,
                pose: ImagePose::default(),
                brackets,
                merged_cache_path: None,
                enabled: true,
            });
        }

        let project = StitchProject {
            version: 1,
            lenses,
            views,
            control_points: Vec::new(),
            output: OutputSpec {
                width: 4096,
                height: 2048,
                projection: OutputProjection::Equirectangular,
                fov_deg: [360.0, 180.0],
                tile_size: 1024,
                pyramid_levels: 5,
                output_path: PathBuf::from("panorama.exr"),
            },
            post_edits: stitch_core::model::PostEditStack::default(),
        };

        on_progress(1.0, "Images loaded.");
        Ok(Self {
            assets,
            project,
            align_summary: None,
            seam_dims: (0, 0),
            seam_labels: Vec::new(),
            gpu,
            warp_pipe,
        })
    }

    /// Loads an existing saved `StitchProject` (`.rustorama`, `.json`, or `.toml`)
    /// and its referenced source images.
    pub fn from_project_file(
        path: &Path,
        mut on_progress: impl FnMut(f32, &str),
    ) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read project {}", path.display()))?;
        let project: StitchProject = if ext == "toml" {
            toml::from_str(&text)?
        } else {
            serde_json::from_str(&text)?
        };
        let mut all_paths = Vec::new();
        let bpv = project.views.first().map(|v| v.brackets.len()).unwrap_or(1).max(1);
        for v in &project.views {
            for b in &v.brackets {
                all_paths.push(b.path.clone());
            }
        }
        let mut session = Self::from_images(&all_paths, bpv, None, &mut on_progress)?;
        session.project = project;
        Ok(session)
    }

    /// Runs DoG/RootSIFT feature extraction, 2-point Spherical RANSAC, MST pose init,
    /// and two-stage Sparse Schur-Complement Bundle Adjustment (transactional: rolls back on error).
    pub fn align_and_optimize(
        &mut self,
        opts: &AlignOptions,
        on_progress: impl FnMut(f32, &str),
    ) -> Result<AlignSummary> {
        self.align_and_optimize_cancellable(opts, None, on_progress)
    }

    /// Transactional, cancellable alignment & two-stage Bundle Adjustment.
    /// Snapshots `self.project` before mutating and rolls back automatically on error or cancel.
    pub fn align_and_optimize_cancellable(
        &mut self,
        opts: &AlignOptions,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        mut on_progress: impl FnMut(f32, &str),
    ) -> Result<AlignSummary> {
        let project_backup = self.project.clone();
        let summary_backup = self.align_summary.clone();
        let res = self.align_and_optimize_inner(opts, cancel, &mut on_progress);
        if res.is_err() {
            self.project = project_backup;
            self.align_summary = summary_backup;
        }
        res
    }

    fn align_and_optimize_inner(
        &mut self,
        opts: &AlignOptions,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        on_progress: &mut impl FnMut(f32, &str),
    ) -> Result<AlignSummary> {
        let check_cancel = || -> Result<()> {
            if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                bail!("Alignment cancelled by user");
            }
            Ok(())
        };
        check_cancel()?;
        let n_views = self.assets.len();
        ensure!(n_views >= 2, "Need at least 2 views to align");

        on_progress(0.10, "Extracting DoG / RootSIFT keypoints...");
        let feat_cfg = FeatureConfig::default();
        let proxy_kps: Vec<(f64, f64, Vec<Keypoint>)> = self
            .assets
            .par_iter()
            .map(|asset| {
                let (pw, ph, lum) = asset.image.to_luminance_proxy(1600);
                let kps = detect_and_describe(pw, ph, &lum, &feat_cfg);
                let sx = asset.image.width as f64 / pw as f64;
                let sy = asset.image.height as f64 / ph as f64;
                (sx, sy, kps)
            })
            .collect();
        let total_keypoints: usize = proxy_kps.iter().map(|(_, _, k)| k.len()).sum();
        check_cancel()?;

        on_progress(0.35, "Matching descriptors & running Multi-FOV Spherical RANSAC...");
        let mut pair_jobs = Vec::new();
        for i in 0..n_views {
            for j in (i + 1)..n_views {
                pair_jobs.push((i, j));
            }
        }

        // Compute raw descriptor matches ONCE across all pairs in parallel
        let raw_pair_matches: Vec<(usize, usize, Vec<(usize, usize)>)> = pair_jobs
            .par_iter()
            .filter_map(|&(i, j)| {
                let (_, _, ref kpa) = proxy_kps[i];
                let (_, _, ref kpb) = proxy_kps[j];
                let m = match_descriptors(kpa, kpb, opts.lowe_ratio);
                (m.len() >= 8).then_some((i, j, m))
            })
            .collect();

        let total_raw_matches: usize = raw_pair_matches.iter().map(|(_, _, m)| m.len()).sum();

        let verify_with_lenses =
            |test_lenses: &BTreeMap<u32, CameraIntrinsics>| -> Vec<(PairwiseRotation, Vec<(usize, usize)>)> {
                raw_pair_matches
                    .par_iter()
                    .filter_map(|(i, j, raw_matches)| {
                        let (sxa, sya, ref kpa) = proxy_kps[*i];
                        let (sxb, syb, ref kpb) = proxy_kps[*j];
                        let lens_a = &test_lenses[&self.project.views[*i].lens_id];
                        let lens_b = &test_lenses[&self.project.views[*j].lens_id];

                        let mut rays_a = Vec::with_capacity(raw_matches.len());
                        let mut rays_b = Vec::with_capacity(raw_matches.len());
                        let mut kept = Vec::with_capacity(raw_matches.len());

                        for &(ia, ib) in raw_matches {
                            let uva = Vector2::new(kpa[ia].x as f64 * sxa, kpa[ia].y as f64 * sya);
                            let uvb = Vector2::new(kpb[ib].x as f64 * sxb, kpb[ib].y as f64 * syb);
                            if let (Some(ra), Some(rb)) =
                                (lens_a.unproject_pixel(uva), lens_b.unproject_pixel(uvb))
                            {
                                rays_a.push(ra);
                                rays_b.push(rb);
                                kept.push((ia, ib));
                            }
                        }
                        let pr = estimate_relative_rotation_ransac(*i, *j, &rays_a, &rays_b, 0.045, 700)?;
                        Some((pr, kept))
                    })
                    .collect()
            };

        let mut verified_pairs = verify_with_lenses(&self.project.lenses);

        // If initial EXIF focal length / lens model verified fewer than (n_views - 1) pairs,
        // sweep candidate rectilinear focal scales + EquidistantFisheye on the already-matched descriptors!
        if verified_pairs.len() < n_views.saturating_sub(1) && !raw_pair_matches.is_empty() {
            on_progress(0.45, "Sweeping wide-angle / fisheye focal hypotheses...");
            let mut best_inliers: usize = verified_pairs
                .iter()
                .map(|(pr, _)| pr.inlier_indices.len())
                .sum();
            let mut best_lenses = self.project.lenses.clone();

            let rect_scales = [0.35_f64, 0.55, 0.78, 1.35, 1.9];
            for scale in rect_scales {
                let mut cand = self.project.lenses.clone();
                for l in cand.values_mut() {
                    l.projection = stitch_core::model::LensProjection::Rectilinear;
                    l.focal_px = (l.focal_px * scale).max(150.0);
                }
                let res = verify_with_lenses(&cand);
                let score: usize = res.iter().map(|(pr, _)| pr.inlier_indices.len()).sum();
                if score > best_inliers {
                    best_inliers = score;
                    best_lenses = cand;
                    verified_pairs = res;
                }
            }

            // Also test EquidistantFisheye hypotheses (8mm–15mm circular/full-frame fisheye DNGs)
            for frac in [0.28_f64, 0.36, 0.48] {
                let mut cand = self.project.lenses.clone();
                for l in cand.values_mut() {
                    l.projection = stitch_core::model::LensProjection::EquidistantFisheye;
                    l.focal_px = (l.dimensions[0].max(l.dimensions[1]) as f64) * frac;
                }
                let res = verify_with_lenses(&cand);
                let score: usize = res.iter().map(|(pr, _)| pr.inlier_indices.len()).sum();
                if score > best_inliers {
                    best_inliers = score;
                    best_lenses = cand;
                    verified_pairs = res;
                }
            }
            self.project.lenses = best_lenses;
        }

        if verified_pairs.is_empty() {
            bail!(
                "No overlapping pairs survived RANSAC ({total_keypoints} keypoints across {n_views} views, {total_raw_matches} raw matches). Check image overlap, lens model, or Brackets/View."
            );
        }

        on_progress(0.55, "Building MST pose graph & centering panorama...");
        let pair_rots: Vec<PairwiseRotation> =
            verified_pairs.iter().map(|(pr, _)| pr.clone()).collect();
        let (mut init_poses, connected) = initialize_global_poses_mst(n_views, &pair_rots);

        // Center average optical axis onto +Z
        let mut avg_dir = Vector3::<f64>::zeros();
        let mut conn_count = 0usize;
        for (i, &c) in connected.iter().enumerate() {
            if c {
                avg_dir += init_poses[i] * Vector3::z();
                conn_count += 1;
            }
        }
        if conn_count > 0 && avg_dir.norm() > 1e-6 {
            let avg_dir = avg_dir.normalize();
            let yaw = avg_dir.x.atan2(avg_dir.z);
            let pitch = (-avg_dir.y).asin();
            let recenter = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), -pitch)
                * UnitQuaternion::from_axis_angle(&Vector3::y_axis(), -yaw);
            for q in &mut init_poses {
                *q = recenter * *q;
            }
        }

        let mut control_points = Vec::new();
        for (pr, matches) in &verified_pairs {
            if !connected[pr.view_a] || !connected[pr.view_b] {
                continue;
            }
            let (sxa, sya, ref kpa) = proxy_kps[pr.view_a];
            let (sxb, syb, ref kpb) = proxy_kps[pr.view_b];
            for &m_idx in &pr.inlier_indices {
                let (ia, ib) = matches[m_idx];
                control_points.push(ControlPoint {
                    view_a: pr.view_a as u32,
                    view_b: pr.view_b as u32,
                    uv_a: [kpa[ia].x as f64 * sxa, kpa[ia].y as f64 * sya],
                    uv_b: [kpb[ib].x as f64 * sxb, kpb[ib].y as f64 * syb],
                    weight: 1.0,
                    kind: ControlPointKind::Normal,
                });
            }
        }

        for i in 0..n_views {
            self.project.views[i].pose.cam_to_world = init_poses[i];
            self.project.views[i].enabled = connected[i];
        }
        self.project.control_points = control_points;

        on_progress(0.70, "Running Stage-1 Bundle Adjustment (poses + focal)...");
        let stage1_cfg = SolverConfig {
            max_iterations: 40,
            huber_delta_px: 2.0,
            intrinsic_mask: IntrinsicLockMask {
                optimize_focal: true,
                optimize_principal: false,
                optimize_radial: [false, false, false],
                optimize_tangential: false,
            },
            ..Default::default()
        };
        check_cancel()?;
        let rep1 = stitch_core::bundle_adjust::solve_bundle_adjustment_with_cancel(
            &mut self.project,
            &stage1_cfg,
            cancel,
        )
        .context("Stage 1 bundle adjustment failed")?;

        // Prune residual outliers
        let thresh = opts.prune_threshold_px;
        self.project.control_points.retain(|cp| {
            if cp.kind != ControlPointKind::Normal {
                return true;
            }
            let va = &self.project.views[cp.view_a as usize];
            let vb = &self.project.views[cp.view_b as usize];
            let la = &self.project.lenses[&va.lens_id];
            let lb = &self.project.lenses[&vb.lens_id];
            if let (Some(ga), Some(gb)) = (
                la.unproject_pixel(Vector2::new(cp.uv_a[0], cp.uv_a[1])),
                lb.unproject_pixel(Vector2::new(cp.uv_b[0], cp.uv_b[1])),
            ) {
                let wa = va.pose.cam_to_world * ga;
                let wb = vb.pose.cam_to_world * gb;
                let f_bar = (la.focal_px * lb.focal_px).sqrt();
                (f_bar * (wa - wb)).norm() <= thresh
            } else {
                false
            }
        });

        let mut final_rms_px = rep1.final_rms_px;
        if opts.optimize_distortion && self.project.control_points.len() >= 30 {
            on_progress(0.88, "Running Stage-2 Bundle Adjustment (+ radial a,b,c)...");
            let stage2_cfg = SolverConfig {
                max_iterations: 50,
                huber_delta_px: 1.5,
                intrinsic_mask: IntrinsicLockMask {
                    optimize_focal: true,
                    optimize_principal: opts.optimize_principal,
                    optimize_radial: [true, true, true],
                    optimize_tangential: false,
                },
                ..Default::default()
            };
            check_cancel()?;
            let rep2 = stitch_core::bundle_adjust::solve_bundle_adjustment_with_cancel(
                &mut self.project,
                &stage2_cfg,
                cancel,
            )
            .context("Stage 2 bundle adjustment failed")?;
            final_rms_px = rep2.final_rms_px;
        }

        let primary_lens = self.project.lenses.values().next().unwrap();
        let summary = AlignSummary {
            total_keypoints,
            verified_pairs: verified_pairs.len(),
            inlier_control_points: self.project.control_points.len(),
            connected_views: conn_count,
            stage1_rms_px: rep1.final_rms_px,
            final_rms_px,
            solved_focal_px: primary_lens.focal_px,
            solved_radial_abc: primary_lens.radial_abc,
        };
        self.align_summary = Some(summary.clone());

        // Automatically level the panorama horizon plane (eliminates the U-shaped equirectangular wave!)
        self.level_horizon();

        on_progress(1.0, "Alignment, Bundle Adjustment & Horizon Leveling complete.");
        Ok(summary)
    }

    /// Automatically levels the global panorama frame so the camera ring lies flat on the
    /// equirectangular horizon (`y = 0`, zenith `-Y` straight up) and centers the mean view onto `+Z`.
    /// Eliminates the classic curved/U-shaped equirectangular horizon caused by pitched/rolled View 0.
    pub fn level_horizon(&mut self) {
        let active: Vec<usize> = self.active_view_indices();
        if active.is_empty() {
            return;
        }

        // Camera optical axes (+Z) and camera-up vectors (-Y) in current world frame
        let dirs: Vec<Vector3<f64>> = active
            .iter()
            .map(|&i| (self.project.views[i].pose.cam_to_world * Vector3::z()).normalize())
            .collect();
        // Estimate true world-up (zenith) vector:
        // 1. Average camera-up vectors `R_i * (0, -1, 0)` gives the coarse vertical direction.
        let avg_cam_up = active
            .iter()
            .map(|&i| self.project.views[i].pose.cam_to_world * (-Vector3::y()))
            .fold(Vector3::<f64>::zeros(), |acc, v| acc + v);
        let coarse_up = if avg_cam_up.norm() > 1e-6 {
            avg_cam_up.normalize()
        } else {
            -Vector3::y()
        };

        let mut up_est = coarse_up;
        let mut solved_from_geometry = false;

        // 2. Exact Multi-Row / Arbitrary-Pitch Tripod Leveling via Camera Right-Axes `x_i = R_i * (1, 0, 0)`:
        //    For EVERY leveled camera regardless of pitch (+20°, +12°, +60°, -30°), focal length (14mm + 28mm),
        //    or uneven spacing, its horizontal sensor right-axis `x_i` is strictly perpendicular to true zenith `z`
        //    (`x_i · z = 0`). Thus the smallest eigenvector of `sum(x_i * x_i^T)` recovers the exact unbiased
        //    vertical zenith axis and eliminates sinusoidal horizon waves!
        if active.len() >= 2 {
            let mut cov_x = nalgebra::Matrix3::<f64>::zeros();
            for &i in &active {
                let rx = (self.project.views[i].pose.cam_to_world * Vector3::x()).normalize();
                cov_x += rx * rx.transpose();
            }
            let eig = cov_x.symmetric_eigen();
            let mut order = [0usize, 1, 2];
            order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
            let min_val = eig.eigenvalues[order[0]].max(0.0);
            let mid_val = eig.eigenvalues[order[1]].max(0.0);
            let mut normal = eig.eigenvectors.column(order[0]).into_owned().normalize();
            if normal.dot(&coarse_up) < 0.0 {
                normal = -normal;
            }
            if normal.dot(&coarse_up) > 0.72 && mid_val > min_val * 2.0 + 0.05 {
                up_est = normal;
                solved_from_geometry = true;
            }
        }

        // 3. Fallback: Centered PCA on viewing directions `d_i - mean_d` for narrow single-row pans
        if !solved_from_geometry && dirs.len() >= 3 {
            let mean_d = dirs
                .iter()
                .fold(Vector3::<f64>::zeros(), |acc, d| acc + d)
                / dirs.len() as f64;
            let mut cov = nalgebra::Matrix3::<f64>::zeros();
            for d in &dirs {
                let c = d - mean_d;
                cov += c * c.transpose();
            }
            let eig = cov.symmetric_eigen();
            let mut order = [0usize, 1, 2];
            order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
            let min_val = eig.eigenvalues[order[0]].max(0.0);
            let mid_val = eig.eigenvalues[order[1]].max(0.0);
            let mut normal = eig.eigenvectors.column(order[0]).into_owned().normalize();
            if normal.dot(&coarse_up) < 0.0 {
                normal = -normal;
            }
            if normal.dot(&coarse_up) > 0.72 && mid_val > min_val * 2.5 + 1e-3 {
                up_est = normal;
                solved_from_geometry = true;
            }
        }

        // 4. Fallback for 2-frame pans: average unit rotation axes of horizontally-panned pairs
        if !solved_from_geometry && active.len() >= 2 {
            let mut axis_sum = Vector3::<f64>::zeros();
            let mut weight_sum = 0.0_f64;
            for a in 0..active.len() {
                let qa = self.project.views[active[a]].pose.cam_to_world;
                for b in (a + 1)..active.len() {
                    let qb = self.project.views[active[b]].pose.cam_to_world;
                    let rel = qb * qa.inverse();
                    let angle = rel.angle();
                    if angle > 5.0_f64.to_radians() && angle < 170.0_f64.to_radians()
                        && let Some(axis_unit) = rel.axis()
                    {
                        let mut axis = axis_unit.into_inner();
                        let align = axis.dot(&coarse_up);
                        if align.abs() > 0.80 {
                            if align < 0.0 {
                                axis = -axis;
                            }
                            let w = angle.sin().max(0.05);
                            axis_sum += axis * w;
                            weight_sum += w;
                        }
                    }
                }
            }
            if weight_sum > 0.0 && axis_sum.norm() > 1e-6 {
                up_est = axis_sum.normalize();
            }
        }

        // Rotate world so `up_est` aligns with `-Y` (zenith up in our +Y-down equirectangular frame)
        let target_up = -Vector3::y();
        let r_level = UnitQuaternion::rotation_between(&up_est, &target_up)
            .unwrap_or_else(UnitQuaternion::identity);

        for v in &mut self.project.views {
            v.pose.cam_to_world = r_level * v.pose.cam_to_world;
        }

        // Re-center horizontal azimuth around +Z (lon = 0) so partial panoramas sit centered
        let avg_horiz = active
            .iter()
            .map(|&i| {
                let d = self.project.views[i].pose.cam_to_world * Vector3::z();
                Vector3::new(d.x, 0.0, d.z)
            })
            .fold(Vector3::<f64>::zeros(), |acc, v| acc + v);
        if avg_horiz.norm() > 1e-3 {
            let yaw = avg_horiz.x.atan2(avg_horiz.z);
            let r_yaw = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), -yaw);
            for v in &mut self.project.views {
                v.pose.cam_to_world = r_yaw * v.pose.cam_to_world;
            }
        }
    }

    /// Computes coarse equirectangular warps on GPU, solves photometric exposure trims,
    /// and computes cylindrical ±180° Boykov-Kolmogorov optimal seams.
    pub fn solve_exposure_and_seams(
        &mut self,
        enable_exposure_comp: bool,
        bright_source_luminance: f32,
        on_progress: impl FnMut(f32, &str),
    ) -> Result<Vec<f64>> {
        self.solve_photometry_and_seams(
            enable_exposure_comp,
            false,
            false,
            bright_source_luminance,
            on_progress,
        )
    }

    /// Full photometric calibration (Exposure EV + Per-Channel White Balance + Radial Vignetting)
    /// followed by cylindrical ±180° Boykov-Kolmogorov optimal seam finding.
    pub fn solve_photometry_and_seams(
        &mut self,
        enable_exposure_comp: bool,
        enable_wb_comp: bool,
        enable_vignetting_comp: bool,
        bright_source_luminance: f32,
        mut on_progress: impl FnMut(f32, &str),
    ) -> Result<Vec<f64>> {
        let active_views = self.active_view_indices();
        ensure!(!active_views.is_empty(), "No enabled views");

        let seam_w = 1024usize;
        let seam_h = 512usize;
        let mut coarse_views = Vec::with_capacity(active_views.len());
        let mut coarse_r2 = Vec::with_capacity(active_views.len());

        // Reset vignetting before measuring raw overlaps
        for lens in self.project.lenses.values_mut() {
            lens.vignetting = [0.0, 0.0, 0.0];
        }

        on_progress(0.20, "Warping coarse views on GPU for photometry & seams...");
        for (dense_i, &v_idx) in active_views.iter().enumerate() {
            let view = &self.project.views[v_idx];
            let lens = &self.project.lenses[&view.lens_id];
            let img = &self.assets[v_idx].image;

            let mut raw_pose = view.pose.clone();
            raw_pose.exposure_ev_offset = 0.0;
            raw_pose.wb_gain_rgb = [1.0, 1.0, 1.0];

            let uniforms = WarpUniformsGpu::from_view(
                lens,
                &raw_pose,
                [seam_w as u32, seam_h as u32],
                [0, 0],
                [seam_w as u32, seam_h as u32],
                [0, 0],
                [img.width, img.height],
            );
            let warped = self
                .warp_pipe
                .warp_tile_blocking(&self.gpu.device, &self.gpu.queue, &uniforms, &img.pixels);
            let opt_axis_world = view.pose.cam_to_world * Vector3::z();
            let r_w2c = view.pose.world_to_cam_matrix();
            let r_norm = lens.half_minor_axis();
            let pp = lens.principal_point();

            let mut linear_rgb = Vec::with_capacity(seam_w * seam_h);
            let mut validity = Vec::with_capacity(seam_w * seam_h);
            let mut center_weight = Vec::with_capacity(seam_w * seam_h);
            let mut r2_map = vec![0.0_f32; seam_w * seam_h];

            for y in 0..seam_h {
                let lat = ((y as f64 + 0.5) / seam_h as f64 - 0.5) * std::f64::consts::PI;
                let (sin_lat, cos_lat) = lat.sin_cos();
                for x in 0..seam_w {
                    let idx = y * seam_w + x;
                    let p = warped[idx];
                    linear_rgb.push([p[0], p[1], p[2]]);
                    if p[3] > 0.5 {
                        let mut flags = MASK_VALID;
                        if p[0].max(p[1]).max(p[2]) >= bright_source_luminance * 4.0 {
                            flags |= MASK_CLIPPED_LOWER_BOUND;
                        }
                        validity.push(flags);
                        let lon = ((x as f64 + 0.5) / seam_w as f64 - 0.5) * std::f64::consts::TAU;
                        let ray = Vector3::new(cos_lat * lon.sin(), sin_lat, cos_lat * lon.cos());
                        let cos_ang = ray.dot(&opt_axis_world).clamp(0.0, 1.0) as f32;
                        center_weight.push(cos_ang * cos_ang);

                        if enable_vignetting_comp
                            && let Some(uv) = lens.project_ray(&(r_w2c * ray))
                        {
                            let dx = (uv.x - pp.x) / r_norm;
                            let dy = (uv.y - pp.y) / r_norm;
                            r2_map[idx] = (dx * dx + dy * dy) as f32;
                        }
                    } else {
                        validity.push(0);
                        center_weight.push(0.0);
                    }
                }
            }

            coarse_r2.push(r2_map);
            coarse_views.push(CoarseWarpedView {
                view_id: dense_i as u16,
                linear_rgb,
                validity,
                center_weight,
            });
        }

        // Optional radial vignetting estimation: gain(r) = 1 + v1*r^2 + v2*r^4
        if enable_vignetting_comp {
            on_progress(0.45, "Estimating radial lens vignetting...");
            let (v1, v2) = solve_radial_vignetting(&coarse_views, &coarse_r2);
            for lens in self.project.lenses.values_mut() {
                lens.vignetting = [v1, v2, 0.0];
            }
            for (k, cv) in coarse_views.iter_mut().enumerate() {
                let r2s = &coarse_r2[k];
                for p in 0..cv.linear_rgb.len() {
                    if (cv.validity[p] & MASK_VALID) != 0 {
                        let r2 = r2s[p] as f64;
                        let vig = (1.0 + v1 * r2 + v2 * r2 * r2).max(0.25) as f32;
                        cv.linear_rgb[p][0] /= vig;
                        cv.linear_rgb[p][1] /= vig;
                        cv.linear_rgb[p][2] /= vig;
                    }
                }
            }
        }

        let ev_offsets = if enable_exposure_comp {
            on_progress(0.55, "Solving Brown & Lowe photometric exposure gains...");
            solve_exposure_ev_offsets(&coarse_views)
        } else {
            vec![0.0; active_views.len()]
        };

        let wb_gains = if enable_wb_comp {
            on_progress(0.65, "Solving per-channel RGB white balance gains...");
            solve_wb_channel_gains(&coarse_views, &ev_offsets)
        } else {
            vec![[1.0, 1.0, 1.0]; active_views.len()]
        };

        for (dense_i, &v_idx) in active_views.iter().enumerate() {
            let ev = ev_offsets[dense_i];
            let wb = wb_gains[dense_i];
            self.project.views[v_idx].pose.exposure_ev_offset = ev;
            self.project.views[v_idx].pose.wb_gain_rgb = wb;
            let gain = 2.0_f64.powf(ev);
            let gr = (gain * wb[0]) as f32;
            let gg = (gain * wb[1]) as f32;
            let gb = (gain * wb[2]) as f32;
            for rgb in &mut coarse_views[dense_i].linear_rgb {
                rgb[0] *= gr;
                rgb[1] *= gg;
                rgb[2] *= gb;
            }
        }

        on_progress(0.78, "Solving cylindrical ±180° Boykov-Kolmogorov optimal seams...");
        let seam_cfg = SeamConfig {
            width: seam_w,
            height: seam_h,
            wrap_horizontal_360: true,
            bright_source_luminance,
            max_sweeps: 2,
        };
        self.seam_labels = compute_multiview_seams(&coarse_views, &seam_cfg);
        self.seam_dims = (seam_w, seam_h);

        on_progress(1.0, "Photometry & seams solved.");
        Ok(ev_offsets)
    }

    /// Exports a layered Photoshop `.psd` file with the blended composite plus each warped view as a layer.
    pub fn export_layered_psd(
        &self,
        composite: &LinearImage,
        opts: &RenderOptions,
        path: &Path,
        exposure_ev: f32,
        mut on_progress: impl FnMut(f32, &str),
    ) -> Result<()> {
        let active_views = self.active_view_indices();
        let mut rendered_layers: Vec<(String, LinearImage)> = Vec::with_capacity(active_views.len());
        let w = composite.width;
        let h = composite.height;

        for (i, &v_idx) in active_views.iter().enumerate() {
            on_progress(
                i as f32 / active_views.len().max(1) as f32,
                &format!("Warping PSD layer {}/{}...", i + 1, active_views.len()),
            );
            let view = &self.project.views[v_idx];
            let lens = &self.project.lenses[&view.lens_id];
            let img = &self.assets[v_idx].image;
            let uniforms = WarpUniformsGpu::from_view_projected(
                lens,
                &view.pose,
                opts.projection,
                opts.fov_deg,
                [w, h],
                [0, 0],
                [w, h],
                [0, 0],
                [img.width, img.height],
            );
            let pixels =
                self.warp_pipe
                    .warp_tile_blocking(&self.gpu.device, &self.gpu.queue, &uniforms, &img.pixels);
            rendered_layers.push((
                self.assets[v_idx].label.clone(),
                LinearImage {
                    width: w,
                    height: h,
                    pixels,
                },
            ));
        }

        let psd_inputs: Vec<stitch_io::psd::PsdLayerInput<'_>> = rendered_layers
            .iter()
            .map(|(name, image)| stitch_io::psd::PsdLayerInput {
                name: name.clone(),
                image,
            })
            .collect();
        stitch_io::psd::write_layered_psd(path, composite, &psd_inputs, exposure_ev)?;
        on_progress(1.0, "Layered PSD written.");
        Ok(())
    }

    /// Renders the full panorama on GPU using tiled inverse warping and pre-allocated multi-band Laplacian blending.
    pub fn render_tiled_linear(
        &self,
        opts: &RenderOptions,
        on_progress: impl FnMut(f32, &str),
    ) -> Result<LinearImage> {
        self.render_tiled_linear_cancellable(opts, None, on_progress)
    }

    /// Cancellable GPU tiled renderer with adaptive tile-size clamping against probed GPU capabilities.
    pub fn render_tiled_linear_cancellable(
        &self,
        opts: &RenderOptions,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        mut on_progress: impl FnMut(f32, &str),
    ) -> Result<LinearImage> {
        let active_views = self.active_view_indices();
        ensure!(!active_views.is_empty(), "No enabled views to render");
        ensure!(
            !self.seam_labels.is_empty(),
            "Call solve_exposure_and_seams() before rendering"
        );

        let safe_tile_size = opts
            .tile_size
            .clamp(256, self.gpu.capabilities.recommended_tile_size.max(512));
        let blend_params = PyramidBlendParams {
            inner_tile_size: safe_tile_size,
            num_levels: opts.pyramid_levels.clamp(2, 7),
            bright_source_start: opts.bright_source_start,
            bright_source_full: opts.bright_source_full,
        };
        let apron = blend_params.apron_px() as i32;
        let padded_size = blend_params.padded_tile_size();
        let blender = TilePyramidBlender::new(
            &self.gpu.device,
            blend_params,
            self.gpu.supports_clear_texture,
        );

        let pano_w = opts.width;
        let pano_h = opts.height;
        let tiles_x = pano_w.div_ceil(safe_tile_size);
        let tiles_y = pano_h.div_ceil(safe_tile_size);
        let total_tiles = (tiles_x * tiles_y).max(1);
        let mut output_img = LinearImage::new(pano_w, pano_h);

        let (seam_w, seam_h) = self.seam_dims;
        let hfov_rad = opts.fov_deg[0].to_radians();
        let vfov_rad = opts.fov_deg[1].to_radians();

        let mut done_tiles = 0u32;
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                    bail!("GPU tiled render cancelled by user");
                }
                done_tiles += 1;
                on_progress(
                    done_tiles as f32 / total_tiles as f32,
                    &format!("Rendering GPU tile {done_tiles}/{total_tiles}..."),
                );

                let inner_x0 = (tx * safe_tile_size) as i32;
                let inner_y0 = (ty * safe_tile_size) as i32;
                let pad_x0 = inner_x0 - apron;
                let pad_y0 = inner_y0 - apron;

                let mut warped_buffers: Vec<(usize, Vec<[f32; 4]>)> = Vec::new();

                for (dense_i, &v_idx) in active_views.iter().enumerate() {
                    let view = &self.project.views[v_idx];
                    let lens = &self.project.lenses[&view.lens_id];
                    let img = &self.assets[v_idx].image;

                    let Some((crop_x, crop_y, crop_w, crop_h)) = compute_source_crop_bbox(
                        lens,
                        &view.pose,
                        opts.projection,
                        opts.fov_deg,
                        pano_w,
                        pano_h,
                        pad_x0,
                        pad_y0,
                        padded_size,
                        padded_size,
                    ) else {
                        continue;
                    };

                    let src_crop = img.crop_subrect(crop_x, crop_y, crop_w, crop_h);
                    let uniforms = WarpUniformsGpu::from_view_projected(
                        lens,
                        &view.pose,
                        opts.projection,
                        opts.fov_deg,
                        [pano_w, pano_h],
                        [pad_x0, pad_y0],
                        [padded_size, padded_size],
                        [crop_x as i32, crop_y as i32],
                        [crop_w, crop_h],
                    );
                    let warped = self.warp_pipe.warp_tile_blocking(
                        &self.gpu.device,
                        &self.gpu.queue,
                        &uniforms,
                        &src_crop,
                    );
                    if warped.iter().any(|p| p[3] > 0.5) {
                        warped_buffers.push((dense_i, warped));
                    }
                }

                if warped_buffers.is_empty() {
                    continue;
                }

                // Sample coarse equirectangular seam label map via exact world-ray lookup
                let n_tile_px = (padded_size * padded_size) as usize;
                let mut mask_buffers: Vec<Vec<f32>> = warped_buffers
                    .iter()
                    .map(|(dense_i, warped)| {
                        let target_label = *dense_i as u16;
                        let mut mask = vec![0.0_f32; n_tile_px];
                        for py in 0..padded_size as i32 {
                            for px in 0..padded_size as i32 {
                                let idx = (py as usize) * (padded_size as usize) + (px as usize);
                                if warped[idx][3] <= 0.5 {
                                    continue;
                                }
                                let lbl = self.lookup_seam_label_at_canvas(
                                    pad_x0 + px,
                                    pad_y0 + py,
                                    pano_w,
                                    pano_h,
                                    opts.projection,
                                    hfov_rad,
                                    vfov_rad,
                                    seam_w,
                                    seam_h,
                                );
                                if lbl == target_label {
                                    mask[idx] = 1.0;
                                }
                            }
                        }
                        mask
                    })
                    .collect();

                // Guarantee zero holes: if a coarse seam cell picked a view whose high-res warp
                // ended a few pixels earlier (e.g. a narrow 28mm frame inside a wider 14mm frame),
                // fall back to any valid covering view so no covered pixel is ever left black.
                for idx in 0..n_tile_px {
                    let any_selected = mask_buffers.iter().any(|m| m[idx] > 0.5);
                    if !any_selected {
                        for (bi, (_, wbuf)) in warped_buffers.iter().enumerate() {
                            if wbuf[idx][3] > 0.5 {
                                mask_buffers[bi][idx] = 1.0;
                                break;
                            }
                        }
                    }
                }

                let blend_inputs: Vec<(&[[f32; 4]], &[f32])> = warped_buffers
                    .iter()
                    .zip(&mask_buffers)
                    .map(|((_, wbuf), mbuf)| (wbuf.as_slice(), mbuf.as_slice()))
                    .collect();

                let blended_tile = blender.blend_padded_tile_blocking(
                    &self.gpu.device,
                    &self.gpu.queue,
                    &blend_inputs,
                );

                let copy_w = safe_tile_size.min(pano_w - inner_x0 as u32);
                let copy_h = safe_tile_size.min(pano_h - inner_y0 as u32);
                let apron_u = apron as u32;
                for y in 0..copy_h {
                    let dst_y = inner_y0 as u32 + y;
                    let pad_y = (y + apron_u) as usize;
                    for x in 0..copy_w {
                        let dst_x = inner_x0 as u32 + x;
                        let mut pix = blended_tile[(y * safe_tile_size + x) as usize];
                        if pix[3] > 0.5 && warped_buffers.len() >= 2 {
                            // Anti-ringing / anti-hole envelope guard:
                            // Across high-contrast seams (e.g., moving clouds near a bright sun edge),
                            // multi-band Laplacian phase mismatch can produce negative overshoot
                            // (dark/purple spots). Clamp each channel cleanly within the valid
                            // overlapping source pixel envelope so dark artifacts are impossible
                            // while preserving 100% of real dark edges and bright HDR highlights.
                            let pad_idx = pad_y * (padded_size as usize) + (x + apron_u) as usize;
                            let mut min_c = [f32::INFINITY; 3];
                            let mut max_c = [0.0_f32; 3];
                            let mut n_cov = 0usize;
                            for (_, wbuf) in &warped_buffers {
                                let wp = wbuf[pad_idx];
                                if wp[3] > 0.5 {
                                    for c in 0..3 {
                                        min_c[c] = min_c[c].min(wp[c]);
                                        max_c[c] = max_c[c].max(wp[c]);
                                    }
                                    n_cov += 1;
                                }
                            }
                            if n_cov >= 2 {
                                for c in 0..3 {
                                    let lo = min_c[c] * 0.85;
                                    let hi = (max_c[c] * 1.25).max(lo);
                                    pix[c] = pix[c].clamp(lo, hi);
                                }
                            }
                        }
                        output_img.set_pixel(dst_x, dst_y, pix);
                    }
                }
            }
        }

        let effective_mode = if opts.crop_valid && opts.crop_fill_mode == CropFillMode::FullCanvas {
            CropFillMode::AutoCrop
        } else {
            opts.crop_fill_mode
        };

        match effective_mode {
            CropFillMode::FullCanvas | CropFillMode::Manual => Ok(output_img),
            CropFillMode::AutoCrop => Ok(output_img.crop_valid_bounds(4)),
            CropFillMode::AutoCropGenFill => {
                let mut cropped = output_img.crop_valid_bounds(4);
                fill_missing_linear_pyramid(&mut cropped);
                Ok(cropped)
            }
        }
    }

    /// Estimates the horizontal and vertical angular span (in degrees) actually covered by enabled views,
    /// so partial panoramas render crisp high-resolution previews without wasting pixels on black void.
    pub fn covered_fov_deg(&self) -> [f64; 2] {
        let mut min_lon = f64::INFINITY;
        let mut max_lon = f64::NEG_INFINITY;
        let mut min_lat = f64::INFINITY;
        let mut max_lat = f64::NEG_INFINITY;
        let mut any = false;

        for v in &self.project.views {
            if !v.enabled {
                continue;
            }
            let lens = &self.project.lenses[&v.lens_id];
            let [w, h] = lens.dimensions;
            for sy in 0..=4 {
                for sx in 0..=4 {
                    let u = (sx as f64 / 4.0) * (w as f64 - 1.0);
                    let vv = (sy as f64 / 4.0) * (h as f64 - 1.0);
                    if let Some(rc) = lens.unproject_pixel(Vector2::new(u, vv)) {
                        let rw = v.pose.cam_to_world * rc;
                        let lon = rw.x.atan2(rw.z).to_degrees();
                        let lat = rw.y.clamp(-1.0, 1.0).asin().to_degrees();
                        min_lon = min_lon.min(lon);
                        max_lon = max_lon.max(lon);
                        min_lat = min_lat.min(lat);
                        max_lat = max_lat.max(lat);
                        any = true;
                    }
                }
            }
        }
        if !any {
            return [360.0, 180.0];
        }
        let span_h = (max_lon - min_lon).abs();
        let span_v = (max_lat - min_lat).abs();
        // If it wraps nearly 360°, keep full 360×180; otherwise tighten around actual coverage
        if span_h > 300.0 {
            [360.0, (span_v * 1.12).clamp(60.0, 180.0)]
        } else {
            [
                (span_h * 1.08).clamp(40.0, 360.0),
                (span_v * 1.14).clamp(25.0, 180.0),
            ]
        }
    }

    /// Computes the per-pixel winning `ViewId` (or `NO_VIEW`) at preview resolution `(w, h)`
    /// so the GUI can BOTH draw crisp 1px seam lines AND highlight any selected filmstrip view's contribution!
    pub fn compute_preview_label_grid(
        &self,
        w: u32,
        h: u32,
        projection: OutputProjection,
        fov_deg: [f64; 2],
    ) -> Vec<u16> {
        let mut grid = vec![NO_VIEW; (w * h) as usize];
        if self.seam_labels.is_empty() {
            return grid;
        }
        let (seam_w, seam_h) = self.seam_dims;
        let hfov_rad = fov_deg[0].to_radians();
        let vfov_rad = fov_deg[1].to_radians();
        for y in 0..h {
            for x in 0..w {
                grid[(y * w + x) as usize] = self.lookup_seam_label_at_canvas(
                    x as i32,
                    y as i32,
                    w,
                    h,
                    projection,
                    hfov_rad,
                    vfov_rad,
                    seam_w,
                    seam_h,
                );
            }
        }
        grid
    }

    /// Overlays crisp 1px cyan (`#38BDF8`) dashed seam boundaries onto an RGBA8 preview buffer.
    pub fn overlay_seams_rgba8(
        &self,
        rgba: &mut [u8],
        w: u32,
        h: u32,
        projection: OutputProjection,
        fov_deg: [f64; 2],
    ) {
        if self.seam_labels.is_empty() {
            return;
        }
        let (seam_w, seam_h) = self.seam_dims;
        let hfov_rad = fov_deg[0].to_radians();
        let vfov_rad = fov_deg[1].to_radians();

        let mut grid = vec![NO_VIEW; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                grid[(y * w + x) as usize] = self.lookup_seam_label_at_canvas(
                    x as i32,
                    y as i32,
                    w,
                    h,
                    projection,
                    hfov_rad,
                    vfov_rad,
                    seam_w,
                    seam_h,
                );
            }
        }

        for y in 1..(h.saturating_sub(1)) {
            for x in 1..(w.saturating_sub(1)) {
                let c = grid[(y * w + x) as usize];
                if c == NO_VIEW {
                    continue;
                }
                let r = grid[(y * w + x + 1) as usize];
                let d = grid[((y + 1) * w + x) as usize];
                let is_seam = (r != NO_VIEW && r != c) || (d != NO_VIEW && d != c);
                if is_seam && ((x + y) / 6) % 2 == 0 {
                    let idx = ((y * w + x) * 4) as usize;
                    if idx + 3 < rgba.len() {
                        rgba[idx] = 56;
                        rgba[idx + 1] = 189;
                        rgba[idx + 2] = 248;
                        rgba[idx + 3] = 255;
                    }
                }
            }
        }
    }

    pub fn active_view_indices(&self) -> Vec<usize> {
        self.project
            .views
            .iter()
            .enumerate()
            .filter_map(|(i, v)| v.enabled.then_some(i))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn lookup_seam_label_at_canvas(
        &self,
        gx_in: i32,
        gy_in: i32,
        pano_w: u32,
        pano_h: u32,
        projection: OutputProjection,
        hfov_rad: f64,
        vfov_rad: f64,
        seam_w: usize,
        seam_h: usize,
    ) -> u16 {
        let mut gx = gx_in;
        let mut gy = gy_in;
        if projection == OutputProjection::Equirectangular
            && (hfov_rad - std::f64::consts::TAU).abs() < 0.05
            && (vfov_rad - std::f64::consts::PI).abs() < 0.05
        {
            if gy < 0 {
                gy = -gy - 1;
                gx += pano_w as i32 / 2;
            } else if gy >= pano_h as i32 {
                gy = (2 * pano_h as i32 - 1) - gy;
                gx += pano_w as i32 / 2;
            }
            gx = gx.rem_euclid(pano_w as i32);
            let sx = ((gx as f64 / pano_w as f64) * seam_w as f64)
                .floor()
                .clamp(0.0, (seam_w - 1) as f64) as usize;
            let sy = ((gy as f64 / pano_h as f64) * seam_h as f64)
                .floor()
                .clamp(0.0, (seam_h - 1) as f64) as usize;
            return self.seam_labels[sy * seam_w + sx];
        }

        let u_norm = (gx as f64 + 0.5) / pano_w as f64;
        let v_norm = (gy as f64 + 0.5) / pano_h as f64;
        let Some(ray) = projection.unproject_output_ray(u_norm, v_norm, hfov_rad, vfov_rad) else {
            return NO_VIEW;
        };
        let lon = ray.x.atan2(ray.z);
        let lat = ray.y.clamp(-1.0, 1.0).asin();
        let su = (lon / std::f64::consts::TAU + 0.5).rem_euclid(1.0);
        let sv = (lat / std::f64::consts::PI + 0.5).clamp(0.0, 0.999_999);
        let sx = (su * seam_w as f64).floor().clamp(0.0, (seam_w - 1) as f64) as usize;
        let sy = (sv * seam_h as f64).floor().clamp(0.0, (seam_h - 1) as f64) as usize;
        self.seam_labels[sy * seam_w + sx]
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_source_crop_bbox(
    lens: &CameraIntrinsics,
    pose: &ImagePose,
    projection: OutputProjection,
    fov_deg: [f64; 2],
    pano_w: u32,
    pano_h: u32,
    tile_x0: i32,
    tile_y0: i32,
    tile_w: u32,
    tile_h: u32,
) -> Option<(u32, u32, u32, u32)> {
    let r_w2c: Rotation3<f64> = pose.cam_to_world.inverse().to_rotation_matrix();
    let [sw, sh] = lens.dimensions;
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut any_hit = false;

    let hfov_rad = fov_deg[0].to_radians();
    let vfov_rad = fov_deg[1].to_radians();
    let wrap_360 = (fov_deg[0] - 360.0).abs() < 1.0;

    const SAMPLES: u32 = 24;
    for sy in 0..=SAMPLES {
        let py = tile_y0 + ((sy as f64 / SAMPLES as f64) * (tile_h - 1) as f64).round() as i32;
        for sx in 0..=SAMPLES {
            let px = tile_x0 + ((sx as f64 / SAMPLES as f64) * (tile_w - 1) as f64).round() as i32;

            let mut gx = px;
            let mut gy = py;
            if projection == OutputProjection::Equirectangular && wrap_360 {
                if gy < 0 {
                    gy = -gy - 1;
                    gx += pano_w as i32 / 2;
                } else if gy >= pano_h as i32 {
                    gy = (2 * pano_h as i32 - 1) - gy;
                    gx += pano_w as i32 / 2;
                }
                gx = gx.rem_euclid(pano_w as i32);
            } else if wrap_360 {
                gx = gx.rem_euclid(pano_w as i32);
                gy = gy.clamp(0, pano_h as i32 - 1);
            }

            let u_norm = (gx as f64 + 0.5) / pano_w as f64;
            let v_norm = (gy as f64 + 0.5) / pano_h as f64;
            let Some(ray_w) = projection.unproject_output_ray(u_norm, v_norm, hfov_rad, vfov_rad) else {
                continue;
            };
            let ray_c = r_w2c * ray_w;

            if let Some(uv) = lens.project_ray(&ray_c)
                && uv.x >= -32.0
                && uv.y >= -32.0
                && uv.x <= (sw as f64) + 32.0
                && uv.y <= (sh as f64) + 32.0
            {
                any_hit = true;
                min_x = min_x.min(uv.x);
                min_y = min_y.min(uv.y);
                max_x = max_x.max(uv.x);
                max_y = max_y.max(uv.y);
            }
        }
    }

    if !any_hit {
        return None;
    }

    let x0 = (min_x.floor() as i32 - 16).clamp(0, sw as i32 - 1) as u32;
    let y0 = (min_y.floor() as i32 - 16).clamp(0, sh as i32 - 1) as u32;
    let x1 = (max_x.ceil() as i32 + 16).clamp(0, sw as i32 - 1) as u32;
    let y1 = (max_y.ceil() as i32 + 16).clamp(0, sh as i32 - 1) as u32;
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some((x0, y0, x1 - x0 + 1, y1 - y0 + 1))
}

fn solve_exposure_ev_offsets(views: &[CoarseWarpedView]) -> Vec<f64> {
    let k = views.len();
    if k <= 1 {
        return vec![0.0; k];
    }
    let n_pix = views[0].linear_rgb.len();
    let mut a = nalgebra::DMatrix::<f64>::zeros(k, k);
    let mut b = nalgebra::DVector::<f64>::zeros(k);
    let prior_w = 0.05;
    for i in 0..k {
        a[(i, i)] += prior_w;
    }

    for i in 0..k {
        for j in (i + 1)..k {
            let mut sum_log_diff = 0.0_f64;
            let mut count = 0usize;
            for p in 0..n_pix {
                if (views[i].validity[p] & MASK_VALID) != 0
                    && (views[j].validity[p] & MASK_VALID) != 0
                    && (views[i].validity[p] & MASK_CLIPPED_LOWER_BOUND) == 0
                    && (views[j].validity[p] & MASK_CLIPPED_LOWER_BOUND) == 0
                {
                    let ri = views[i].linear_rgb[p];
                    let rj = views[j].linear_rgb[p];
                    let li = (0.2126 * ri[0] + 0.7152 * ri[1] + 0.0722 * ri[2]) as f64;
                    let lj = (0.2126 * rj[0] + 0.7152 * rj[1] + 0.0722 * rj[2]) as f64;
                    if li > 0.01 && lj > 0.01 && li < 12.0 && lj < 12.0 {
                        sum_log_diff += (lj / li).log2();
                        count += 1;
                    }
                }
            }
            if count >= 64 {
                let w = 1.0_f64;
                let mean_diff = sum_log_diff / count as f64;
                a[(i, i)] += w;
                a[(j, j)] += w;
                a[(i, j)] -= w;
                a[(j, i)] -= w;
                b[i] += w * mean_diff;
                b[j] -= w * mean_diff;
            }
        }
    }

    let mut evs = a
        .lu()
        .solve(&b)
        .map(|v| v.as_slice().to_vec())
        .unwrap_or_else(|| vec![0.0; k]);
    let mean = evs.iter().sum::<f64>() / k as f64;
    for e in &mut evs {
        *e = (*e - mean).clamp(-1.5, 1.5);
    }
    evs
}

/// Solves per-view RGB white-balance trim multipliers (`wb_gain_rgb`) across overlapping pixels
/// after exposure equalization, normalized so each view's luminance gain stays near 1.0.
fn solve_wb_channel_gains(views: &[CoarseWarpedView], ev_offsets: &[f64]) -> Vec<[f64; 3]> {
    let k = views.len();
    if k <= 1 {
        return vec![[1.0, 1.0, 1.0]; k];
    }
    let n_pix = views[0].linear_rgb.len();
    let mut out = vec![[1.0_f64; 3]; k];

    for ch in 0..3 {
        let mut a = nalgebra::DMatrix::<f64>::zeros(k, k);
        let mut b = nalgebra::DVector::<f64>::zeros(k);
        let prior_w = 0.25; // Keep WB trims gentle and stable
        for i in 0..k {
            a[(i, i)] += prior_w;
        }
        for i in 0..k {
            let gi = 2.0_f64.powf(ev_offsets[i]);
            for j in (i + 1)..k {
                let gj = 2.0_f64.powf(ev_offsets[j]);
                let mut sum_diff = 0.0_f64;
                let mut count = 0usize;
                for p in 0..n_pix {
                    if (views[i].validity[p] & MASK_VALID) != 0
                        && (views[j].validity[p] & MASK_VALID) != 0
                        && (views[i].validity[p] & MASK_CLIPPED_LOWER_BOUND) == 0
                        && (views[j].validity[p] & MASK_CLIPPED_LOWER_BOUND) == 0
                    {
                        let ci = views[i].linear_rgb[p][ch] as f64 * gi;
                        let cj = views[j].linear_rgb[p][ch] as f64 * gj;
                        if ci > 0.01 && cj > 0.01 && ci < 12.0 && cj < 12.0 {
                            sum_diff += (cj / ci).ln();
                            count += 1;
                        }
                    }
                }
                if count >= 64 {
                    let mean_d = sum_diff / count as f64;
                    a[(i, i)] += 1.0;
                    a[(j, j)] += 1.0;
                    a[(i, j)] -= 1.0;
                    a[(j, i)] -= 1.0;
                    b[i] += mean_d;
                    b[j] -= mean_d;
                }
            }
        }
        if let Some(sol) = a.lu().solve(&b) {
            let mean = sol.iter().sum::<f64>() / k as f64;
            for i in 0..k {
                out[i][ch] = (sol[i] - mean).clamp(-0.35, 0.35).exp();
            }
        }
    }

    // Normalize each view's WB triplet so luminance gain stays ~1.0 (pure chromaticity trim)
    for g in &mut out {
        let luma_g = (0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2]).max(1e-6);
        g[0] /= luma_g;
        g[1] /= luma_g;
        g[2] /= luma_g;
    }
    out
}

/// Estimates shared radial vignetting polynomial `(v1, v2)` where `gain(r) = 1 + v1*r^2 + v2*r^4`
/// from overlapping pixels observed at different radii across views.
fn solve_radial_vignetting(views: &[CoarseWarpedView], r2_maps: &[Vec<f32>]) -> (f64, f64) {
    let k = views.len();
    if k <= 1 {
        return (0.0, 0.0);
    }
    let n_pix = views[0].linear_rgb.len();
    let mut ata = nalgebra::Matrix2::<f64>::new(0.5, 0.0, 0.0, 1.0); // Mild Tikhonov regularization
    let mut atb = nalgebra::Vector2::<f64>::zeros();

    for i in 0..k {
        for j in (i + 1)..k {
            for p in (0..n_pix).step_by(4) {
                if (views[i].validity[p] & MASK_VALID) != 0
                    && (views[j].validity[p] & MASK_VALID) != 0
                    && (views[i].validity[p] & MASK_CLIPPED_LOWER_BOUND) == 0
                    && (views[j].validity[p] & MASK_CLIPPED_LOWER_BOUND) == 0
                {
                    let ri = views[i].linear_rgb[p];
                    let rj = views[j].linear_rgb[p];
                    let li = (0.2126 * ri[0] + 0.7152 * ri[1] + 0.0722 * ri[2]) as f64;
                    let lj = (0.2126 * rj[0] + 0.7152 * rj[1] + 0.0722 * rj[2]) as f64;
                    if li > 0.02 && lj > 0.02 && li < 8.0 && lj < 8.0 {
                        let d2 = r2_maps[i][p] as f64 - r2_maps[j][p] as f64;
                        let d4 = (r2_maps[i][p] as f64).powi(2) - (r2_maps[j][p] as f64).powi(2);
                        if d2.abs() > 0.15 {
                            let y = (li / lj).ln().clamp(-1.0, 1.0);
                            let row = nalgebra::Vector2::new(d2, d4);
                            ata += row * row.transpose();
                            atb += row * y;
                        }
                    }
                }
            }
        }
    }

    if let Some(inv) = ata.try_inverse() {
        let sol = inv * atb;
        // Physical vignetting darkens edges (v1 <= 0)
        (sol.x.clamp(-0.65, 0.05), sol.y.clamp(-0.35, 0.35))
    } else {
        (0.0, 0.0)
    }
}

/// Multi-scale scene-linear push-pull pyramid inpainting for `AutoCropGenFill`:
/// smoothly fills uncovered border/zenith/nadir voids (`alpha < 0.5`) directly in 32-bit linear light
/// so luminance and exposure remain 100% consistent across HDR brackets.
pub fn fill_missing_linear_pyramid(img: &mut LinearImage) {
    let has_holes = img.pixels.iter().any(|p| p[3] < 0.5);
    if !has_holes || img.width < 2 || img.height < 2 {
        return;
    }

    // Build pyramid downward (pull) averaging only valid pixels
    let mut levels: Vec<(u32, u32, Vec<[f32; 4]>)> = Vec::new();
    levels.push((img.width, img.height, img.pixels.clone()));

    while let Some(&(w, h, _)) = levels.last() {
        if w <= 2 && h <= 2 {
            break;
        }
        let nw = w.div_ceil(2);
        let nh = h.div_ceil(2);
        let prev = &levels.last().unwrap().2;
        let mut next = vec![[0.0_f32; 4]; (nw * nh) as usize];
        for y in 0..nh {
            for x in 0..nw {
                let mut rgb = [0.0_f32; 3];
                let mut w_sum = 0.0_f32;
                for dy in 0..2 {
                    let sy = (y * 2 + dy).min(h - 1);
                    for dx in 0..2 {
                        let sx = (x * 2 + dx).min(w - 1);
                        let p = prev[(sy * w + sx) as usize];
                        if p[3] > 0.5 {
                            rgb[0] += p[0];
                            rgb[1] += p[1];
                            rgb[2] += p[2];
                            w_sum += 1.0;
                        }
                    }
                }
                if w_sum > 0.0 {
                    next[(y * nw + x) as usize] = [rgb[0] / w_sum, rgb[1] / w_sum, rgb[2] / w_sum, 1.0];
                }
            }
        }
        levels.push((nw, nh, next));
    }

    // Push upward: fill any uncovered pixels from coarser level with bilinear interpolation
    for lvl in (0..(levels.len() - 1)).rev() {
        let (cw, ch, coarse) = {
            let l = &levels[lvl + 1];
            (l.0, l.1, l.2.clone())
        };
        let (fw, fh, ref mut fine) = levels[lvl];
        for y in 0..fh {
            let fy = ((y as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (ch - 1) as f32);
            let y0 = fy.floor() as u32;
            let y1 = (y0 + 1).min(ch - 1);
            let wy = fy - y0 as f32;
            for x in 0..fw {
                let idx = (y * fw + x) as usize;
                if fine[idx][3] > 0.5 {
                    continue;
                }
                let fx = ((x as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (cw - 1) as f32);
                let x0 = fx.floor() as u32;
                let x1 = (x0 + 1).min(cw - 1);
                let wx = fx - x0 as f32;

                let c00 = coarse[(y0 * cw + x0) as usize];
                let c10 = coarse[(y0 * cw + x1) as usize];
                let c01 = coarse[(y1 * cw + x0) as usize];
                let c11 = coarse[(y1 * cw + x1) as usize];
                let mut rgb = [0.0_f32; 3];
                let mut ws = 0.0_f32;
                for (c, w) in [
                    (c00, (1.0 - wx) * (1.0 - wy)),
                    (c10, wx * (1.0 - wy)),
                    (c01, (1.0 - wx) * wy),
                    (c11, wx * wy),
                ] {
                    if c[3] > 0.5 {
                        rgb[0] += c[0] * w;
                        rgb[1] += c[1] * w;
                        rgb[2] += c[2] * w;
                        ws += w;
                    }
                }
                if ws > 1e-6 {
                    fine[idx] = [rgb[0] / ws, rgb[1] / ws, rgb[2] / ws, 1.0];
                }
            }
        }
    }

    img.pixels = levels.remove(0).2;
}

/// Multi-Scale Coarse-to-Fine PatchMatch Content-Aware Fill (Barnes et al. 2009) + Boundary
/// Illumination Diffusion in 32-bit scene-linear light:
/// - `sample_mask` (red brush, 0..=255): pixels the user explicitly chose to sample texture/color from
/// - `fill_mask` (green brush, 0..=255): soft-feathered target area to fill/replace
///
/// Builds a 5-level Gaussian pyramid (`1/16 -> 1/8 -> 1/4 -> 1/2 -> 1/1`), solves PatchMatch at the
/// coarsest level where even 400px-tall sky/ground holes are < 25px tall, upsamples the NNF cleanly
/// (zero random salt-and-pepper static!), and diffuses boundary illumination deltas across the seam.
/// Guided Generative Fill using Coarse-to-Fine Multi-Scale Pyramid PatchMatch + Boundary
/// Illumination Diffusion (convenience wrapper without horizontal wrap or cancellation).
pub fn apply_guided_gen_fill(
    img: &mut LinearImage,
    sample_mask: &[u8],
    fill_mask: &[u8],
    on_progress: impl FnMut(f32, &str),
) {
    apply_guided_gen_fill_ex(img, sample_mask, fill_mask, false, None, on_progress);
}

/// Guided Generative Fill with optional 360° horizontal wrap-around (`wrap_x`) and cooperative cancellation.
pub fn apply_guided_gen_fill_ex(
    img: &mut LinearImage,
    sample_mask: &[u8],
    fill_mask: &[u8],
    wrap_x: bool,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    mut on_progress: impl FnMut(f32, &str),
) {
    let is_cancelled = || {
        cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed))
    };
    if is_cancelled() {
        return;
    }
    let w = img.width as usize;
    let h = img.height as usize;
    let n = w * h;
    if sample_mask.len() != n || fill_mask.len() != n || w < 8 || h < 8 {
        return;
    }

    let any_fill = fill_mask.iter().any(|&v| v > 8);
    if !any_fill {
        on_progress(0.5, "Filling uncovered canvas margins...");
        fill_missing_linear_pyramid(img);
        on_progress(1.0, "Generative fill complete.");
        return;
    }

    let any_sample = sample_mask
        .iter()
        .enumerate()
        .any(|(i, &v)| v > 8 && img.pixels[i][3] > 0.5);
    if !any_sample {
        on_progress(0.4, "Running multi-scale pyramid inpainting...");
        for i in 0..n {
            if fill_mask[i] > 128 {
                img.pixels[i] = [0.0, 0.0, 0.0, 0.0];
            }
        }
        fill_missing_linear_pyramid(img);
        on_progress(1.0, "Generative fill complete.");
        return;
    }

    on_progress(0.05, "Building 5-level multi-scale PatchMatch pyramid...");

    struct PyrLevel {
        w: usize,
        h: usize,
        pixels: Vec<[f32; 4]>,
        sample: Vec<u8>,
        fill: Vec<u8>,
    }

    let mut levels = vec![PyrLevel {
        w,
        h,
        pixels: img.pixels.clone(),
        sample: sample_mask.to_vec(),
        fill: fill_mask.to_vec(),
    }];

    // Downsample up to 4 times (1/16 scale) while keeping enough resolution for 5x5 patches
    for _ in 0..4 {
        let prev = levels.last().unwrap();
        if prev.w < 64 || prev.h < 32 {
            break;
        }
        let nw = prev.w.div_ceil(2);
        let nh = prev.h.div_ceil(2);
        let mut npix = vec![[0.0_f32; 4]; nw * nh];
        let mut nsmp = vec![0u8; nw * nh];
        let mut nfil = vec![0u8; nw * nh];

        for y in 0..nh {
            for x in 0..nw {
                let mut acc = [0.0_f32; 3];
                let mut wsum = 0.0_f32;
                let mut s_sum = 0u32;
                let mut s_cnt = 0u32;
                let mut f_max = 0u8;
                for dy in 0..2 {
                    let sy = (y * 2 + dy).min(prev.h - 1);
                    for dx in 0..2 {
                        let sx = (x * 2 + dx).min(prev.w - 1);
                        let pi = sy * prev.w + sx;
                        let p = prev.pixels[pi];
                        if p[3] > 0.5 {
                            acc[0] += p[0];
                            acc[1] += p[1];
                            acc[2] += p[2];
                            wsum += 1.0;
                        }
                        if prev.sample[pi] > 8 {
                            s_sum += prev.sample[pi] as u32;
                            s_cnt += 1;
                        }
                        f_max = f_max.max(prev.fill[pi]);
                    }
                }
                let ni = y * nw + x;
                if wsum > 0.0 {
                    npix[ni] = [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum, 1.0];
                }
                if s_cnt >= 2 {
                    nsmp[ni] = (s_sum / s_cnt) as u8;
                }
                nfil[ni] = f_max;
            }
        }
        levels.push(PyrLevel {
            w: nw,
            h: nh,
            pixels: npix,
            sample: nsmp,
            fill: nfil,
        });
    }

    let num_levels = levels.len();
    let mut prev_nnf: Option<(usize, usize, Vec<u32>, Vec<u32>, Vec<[f32; 4]>)> = None;
    let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15 ^ (n as u64);
    let mut next_u64 = || -> u64 {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        rng_state
    };

    // Coarse-to-fine PatchMatch synthesis
    for (step_idx, lvl_idx) in (0..num_levels).rev().enumerate() {
        let frac = 0.12 + 0.76 * (step_idx as f32 / num_levels as f32);
        let lvl = &levels[lvl_idx];
        on_progress(
            frac,
            &format!(
                "Multi-scale PatchMatch level {}/{num_levels} ({}×{})...",
                step_idx + 1,
                lvl.w,
                lvl.h
            ),
        );

        let lw = lvl.w;
        let lh = lvl.h;
        let ln = lw * lh;
        let sample_coords: Vec<(usize, usize)> = (0..lh)
            .flat_map(|y| (0..lw).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let i = y * lw + x;
                lvl.sample[i] > 8 && lvl.pixels[i][3] > 0.5
            })
            .collect();
        if sample_coords.is_empty() {
            continue;
        }

        // Tight bounding box of fill region at this pyramid level
        let mut f_min_x = lw;
        let mut f_max_x = 0usize;
        let mut f_min_y = lh;
        let mut f_max_y = 0usize;
        for y in 0..lh {
            for x in 0..lw {
                if lvl.fill[y * lw + x] > 8 {
                    f_min_x = f_min_x.min(x);
                    f_max_x = f_max_x.max(x);
                    f_min_y = f_min_y.min(y);
                    f_max_y = f_max_y.max(y);
                }
            }
        }
        if f_min_x > f_max_x || f_min_y > f_max_y {
            continue;
        }

        let mut synth = lvl.pixels.clone();
        let mut nnf_x = vec![0u32; ln];
        let mut nnf_y = vec![0u32; ln];
        let mut nnf_cost = vec![f32::INFINITY; ln];
        let n_smp = sample_coords.len();

        if let Some((pw, ph, ref pnx, ref pny, ref psynth)) = prev_nnf {
            // Upsample coherent NNF and synthesized base from coarser level (ZERO static!)
            for y in f_min_y..=f_max_y {
                let py = (y / 2).min(ph - 1);
                for x in f_min_x..=f_max_x {
                    let px = (x / 2).min(pw - 1);
                    let pi = py * pw + px;
                    let li = y * lw + x;
                    let mut sx = (pnx[pi] as usize * 2 + (x & 1)).min(lw - 1);
                    let mut sy = (pny[pi] as usize * 2 + (y & 1)).min(lh - 1);
                    if lvl.sample[sy * lw + sx] <= 8 || lvl.pixels[sy * lw + sx][3] < 0.5 {
                        let (rx, ry) = sample_coords[(next_u64() as usize) % n_smp];
                        sx = rx;
                        sy = ry;
                    }
                    nnf_x[li] = sx as u32;
                    nnf_y[li] = sy as u32;
                    if lvl.fill[li] > 8 {
                        synth[li] = psynth[pi];
                    }
                }
            }
        } else {
            // Coarsest level: seed synth smoothly from sample mean + boundary pyramid prior
            let mut mean_rgb = [0.0_f32; 3];
            for &(sx, sy) in &sample_coords {
                let p = lvl.pixels[sy * lw + sx];
                mean_rgb[0] += p[0];
                mean_rgb[1] += p[1];
                mean_rgb[2] += p[2];
            }
            let inv_s = 1.0 / n_smp as f32;
            mean_rgb[0] *= inv_s;
            mean_rgb[1] *= inv_s;
            mean_rgb[2] *= inv_s;

            for y in f_min_y..=f_max_y {
                for x in f_min_x..=f_max_x {
                    let li = y * lw + x;
                    let (sx, sy) = sample_coords[(next_u64() as usize) % n_smp];
                    nnf_x[li] = sx as u32;
                    nnf_y[li] = sy as u32;
                    if lvl.fill[li] > 8 {
                        synth[li] = [mean_rgb[0], mean_rgb[1], mean_rgb[2], 1.0];
                    }
                }
            }
        }

        let pr: isize = if lvl_idx >= 2 { 2 } else { 3 };
        let iters = if lvl_idx == num_levels - 1 { 6 } else if lvl_idx == 0 { 2 } else { 4 };

        let patch_ssd = |gx: usize, gy: usize, sx: usize, sy: usize, buf: &[[f32; 4]]| -> f32 {
            let mut sum = 0.0_f32;
            let mut cnt = 0.0_f32;
            for dy in -pr..=pr {
                let ty = gy as isize + dy;
                let qy = sy as isize + dy;
                if ty < 0 || ty >= lh as isize || qy < 0 || qy >= lh as isize {
                    continue;
                }
                let trow = ty as usize * lw;
                let qrow = qy as usize * lw;
                for dx in -pr..=pr {
                    let tx_raw = gx as isize + dx;
                    let qx_raw = sx as isize + dx;
                    let (tx, qx) = if wrap_x {
                        (
                            tx_raw.rem_euclid(lw as isize) as usize,
                            qx_raw.rem_euclid(lw as isize) as usize,
                        )
                    } else {
                        if tx_raw < 0
                            || tx_raw >= lw as isize
                            || qx_raw < 0
                            || qx_raw >= lw as isize
                        {
                            continue;
                        }
                        (tx_raw as usize, qx_raw as usize)
                    };
                    let qidx = qrow + qx;
                    if lvl.sample[qidx] <= 8 || lvl.pixels[qidx][3] < 0.5 {
                        sum += 3.0;
                        cnt += 1.0;
                        continue;
                    }
                    let tidx = trow + tx;
                    let tp = buf[tidx];
                    let qp = lvl.pixels[qidx];
                    let wt = if lvl.fill[tidx] <= 8 && lvl.pixels[tidx][3] > 0.5 {
                        4.0
                    } else {
                        1.0
                    };
                    let dr = tp[0] - qp[0];
                    let dg = tp[1] - qp[1];
                    let db = tp[2] - qp[2];
                    sum += (dr * dr + dg * dg + db * db) * wt;
                    cnt += wt;
                }
            }
            if cnt > 0.0 { sum / cnt } else { f32::INFINITY }
        };

        for iter in 0..iters {
            if is_cancelled() {
                return;
            }
            let reverse = iter % 2 == 1;
            let step: isize = if reverse { 1 } else { -1 };
            let ys: Vec<usize> = if reverse {
                (f_min_y..=f_max_y).rev().collect()
            } else {
                (f_min_y..=f_max_y).collect()
            };
            let xs: Vec<usize> = if reverse {
                (f_min_x..=f_max_x).rev().collect()
            } else {
                (f_min_x..=f_max_x).collect()
            };

            for &gy in &ys {
                for &gx in &xs {
                    let li = gy * lw + gx;
                    if lvl.fill[li] <= 8 {
                        continue;
                    }
                    let mut best_x = nnf_x[li] as usize;
                    let mut best_y = nnf_y[li] as usize;
                    let mut best_c = if iter == 0 {
                        patch_ssd(gx, gy, best_x, best_y, &synth)
                    } else {
                        nnf_cost[li]
                    };

                    // Spatial propagation from X and Y neighbors
                    let nx = gx as isize + step;
                    if nx >= f_min_x as isize && nx <= f_max_x as isize {
                        let ni = gy * lw + nx as usize;
                        if lvl.fill[ni] > 8 {
                            let cx = (nnf_x[ni] as isize - step).clamp(0, lw as isize - 1) as usize;
                            let cy = nnf_y[ni] as usize;
                            if lvl.sample[cy * lw + cx] > 8 && lvl.pixels[cy * lw + cx][3] > 0.5 {
                                let c = patch_ssd(gx, gy, cx, cy, &synth);
                                if c < best_c {
                                    best_c = c;
                                    best_x = cx;
                                    best_y = cy;
                                }
                            }
                        }
                    }
                    let ny = gy as isize + step;
                    if ny >= f_min_y as isize && ny <= f_max_y as isize {
                        let ni = ny as usize * lw + gx;
                        if lvl.fill[ni] > 8 {
                            let cx = nnf_x[ni] as usize;
                            let cy = (nnf_y[ni] as isize - step).clamp(0, lh as isize - 1) as usize;
                            if lvl.sample[cy * lw + cx] > 8 && lvl.pixels[cy * lw + cx][3] > 0.5 {
                                let c = patch_ssd(gx, gy, cx, cy, &synth);
                                if c < best_c {
                                    best_c = c;
                                    best_x = cx;
                                    best_y = cy;
                                }
                            }
                        }
                    }

                    // Local + global random probes inside the red-sampled region
                    let probes = if lvl_idx == 0 { 2 } else { 4 };
                    for _ in 0..probes {
                        let (cx, cy) = sample_coords[(next_u64() as usize) % n_smp];
                        let c = patch_ssd(gx, gy, cx, cy, &synth);
                        if c < best_c {
                            best_c = c;
                            best_x = cx;
                            best_y = cy;
                        }
                    }

                    nnf_x[li] = best_x as u32;
                    nnf_y[li] = best_y as u32;
                    nnf_cost[li] = best_c;
                }
            }

            // Coherent 5x5 patch voting reconstruction (smooth, organic, zero static!)
            let mut next_synth = synth.clone();
            next_synth
                .par_chunks_exact_mut(lw)
                .enumerate()
                .for_each(|(gy, row)| {
                    if gy < f_min_y || gy > f_max_y {
                        return;
                    }
                    for gx in f_min_x..=f_max_x {
                        let idx = gy * lw + gx;
                        if lvl.fill[idx] <= 8 {
                            continue;
                        }
                        let mut acc = [0.0_f32; 3];
                        let mut w_sum = 0.0_f32;
                        for dy in -2isize..=2 {
                            let ny = gy as isize + dy;
                            if ny < f_min_y as isize || ny > f_max_y as isize {
                                continue;
                            }
                            for dx in -2isize..=2 {
                                let nx = gx as isize + dx;
                                if nx < f_min_x as isize || nx > f_max_x as isize {
                                    continue;
                                }
                                let ni = ny as usize * lw + nx as usize;
                                if lvl.fill[ni] <= 8 {
                                    continue;
                                }
                                let sx = (nnf_x[ni] as isize - dx).clamp(0, lw as isize - 1) as usize;
                                let sy = (nnf_y[ni] as isize - dy).clamp(0, lh as isize - 1) as usize;
                                let sidx = sy * lw + sx;
                                if lvl.sample[sidx] > 8 && lvl.pixels[sidx][3] > 0.5 {
                                    let sp = lvl.pixels[sidx];
                                    let wt = 1.0 / (1.0 + (dx * dx + dy * dy) as f32);
                                    acc[0] += sp[0] * wt;
                                    acc[1] += sp[1] * wt;
                                    acc[2] += sp[2] * wt;
                                    w_sum += wt;
                                }
                            }
                        }
                        if w_sum > 0.0 {
                            row[gx] = [acc[0] / w_sum, acc[1] / w_sum, acc[2] / w_sum, 1.0];
                        }
                    }
                });
            synth = next_synth;
        }

        prev_nnf = Some((lw, lh, nnf_x, nnf_y, synth));
    }

    // Final step: Smooth boundary illumination matching (eliminates visible horizontal seam!)
    on_progress(0.92, "Matching boundary illumination & blending...");
    if let Some((_, _, _, _, mut final_synth)) = prev_nnf {
        // Compute boundary color offset `orig - synth` right around the edge of fill_mask,
        // diffuse smoothly into the filled region via pull-push pyramid, and add to final_synth.
        let mut delta_img = LinearImage::new(w as u32, h as u32);
        let mut any_boundary = false;
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if fill_mask[idx] <= 8 && img.pixels[idx][3] > 0.5 {
                    let near_fill = (x > 0 && fill_mask[idx - 1] > 8)
                        || (x + 1 < w && fill_mask[idx + 1] > 8)
                        || (y > 0 && fill_mask[idx - w] > 8)
                        || (y + 1 < h && fill_mask[idx + w] > 8);
                    if near_fill {
                        // Compare real boundary pixel against adjacent synthesized pixel
                        let mut s_acc = [0.0_f32; 3];
                        let mut s_cnt = 0.0_f32;
                        for (nx, ny) in [
                            (x.saturating_sub(1), y),
                            ((x + 1).min(w - 1), y),
                            (x, y.saturating_sub(1)),
                            (x, (y + 1).min(h - 1)),
                        ] {
                            let ni = ny * w + nx;
                            if fill_mask[ni] > 8 {
                                s_acc[0] += final_synth[ni][0];
                                s_acc[1] += final_synth[ni][1];
                                s_acc[2] += final_synth[ni][2];
                                s_cnt += 1.0;
                            }
                        }
                        if s_cnt > 0.0 {
                            let op = img.pixels[idx];
                            delta_img.pixels[idx] = [
                                op[0] - s_acc[0] / s_cnt,
                                op[1] - s_acc[1] / s_cnt,
                                op[2] - s_acc[2] / s_cnt,
                                1.0,
                            ];
                            any_boundary = true;
                        }
                    }
                }
            }
        }
        if any_boundary {
            fill_missing_linear_pyramid(&mut delta_img);
            for i in 0..n {
                if fill_mask[i] > 8 {
                    let d = delta_img.pixels[i];
                    final_synth[i][0] = (final_synth[i][0] + d[0]).max(0.0);
                    final_synth[i][1] = (final_synth[i][1] + d[1]).max(0.0);
                    final_synth[i][2] = (final_synth[i][2] + d[2]).max(0.0);
                }
            }
        }

        // Composite into `img` using the soft 0..=255 fill_mask alpha
        for i in 0..n {
            let m = fill_mask[i] as f32 / 255.0;
            if m <= 1e-3 {
                continue;
            }
            let sp = final_synth[i];
            let dst = img.pixels[i];
            if dst[3] < 0.5 {
                img.pixels[i] = [sp[0], sp[1], sp[2], 1.0];
            } else {
                img.pixels[i] = [
                    dst[0] * (1.0 - m) + sp[0] * m,
                    dst[1] * (1.0 - m) + sp[1] * m,
                    dst[2] * (1.0 - m) + sp[2] * m,
                    1.0,
                ];
            }
        }
    }
    on_progress(1.0, "Generative fill complete.");
}

/// Applies a soft circular clone-stamp dab in 32-bit scene-linear light (for removing birds,
/// sensor dust, or minor seam blemishes right inside the viewport).
pub fn apply_clone_stamp(
    img: &mut LinearImage,
    src_x: f32,
    src_y: f32,
    dst_x: f32,
    dst_y: f32,
    radius: f32,
    feather: f32,
) {
    let w = img.width as i32;
    let h = img.height as i32;
    if w <= 0 || h <= 0 || radius < 1.0 {
        return;
    }
    apply_clone_stamp_dab_wrapped(img, src_x, src_y, dst_x, dst_y, radius, feather, false);
}

/// Applies a feathered circular Clone Stamp dab in 32-bit linear space with optional
/// 360° horizontal wrap-around (`wrap_x = true` for equirectangular panoramas).
pub fn apply_clone_stamp_dab_wrapped(
    img: &mut LinearImage,
    src_x: f32,
    src_y: f32,
    dst_x: f32,
    dst_y: f32,
    radius: f32,
    feather: f32,
    wrap_x: bool,
) {
    let w = img.width as i32;
    let h = img.height as i32;
    if w <= 0 || h <= 0 || radius < 1.0 {
        return;
    }
    let r = radius.ceil() as i32;
    let r_f = radius.max(1.0);
    let inner_r = r_f * (1.0 - feather.clamp(0.05, 0.95));
    let dx_off = src_x - dst_x;
    let dy_off = src_y - dst_y;

    let y0 = (dst_y.floor() as i32 - r).max(0);
    let y1 = (dst_y.ceil() as i32 + r).min(h - 1);
    let x0 = if wrap_x {
        dst_x.floor() as i32 - r
    } else {
        (dst_x.floor() as i32 - r).max(0)
    };
    let x1 = if wrap_x {
        dst_x.ceil() as i32 + r
    } else {
        (dst_x.ceil() as i32 + r).min(w - 1)
    };

    let bw = (x1 - x0 + 1).max(0) as usize;
    let bh = (y1 - y0 + 1).max(0) as usize;
    let mut sampled = vec![[0.0_f32; 4]; bw * bh];
    for y in y0..=y1 {
        for x in x0..=x1 {
            let sx_i = (x as f32 + dx_off).round() as i32;
            let sx = if wrap_x {
                sx_i.rem_euclid(w) as u32
            } else {
                sx_i.clamp(0, w - 1) as u32
            };
            let sy = ((y as f32 + dy_off).round() as i32).clamp(0, h - 1) as u32;
            sampled[(y - y0) as usize * bw + (x - x0) as usize] = img.pixel(sx, sy);
        }
    }

    for y in y0..=y1 {
        for x in x0..=x1 {
            let dist = ((x as f32 - dst_x).powi(2) + (y as f32 - dst_y).powi(2)).sqrt();
            if dist > r_f {
                continue;
            }
            let sp = sampled[(y - y0) as usize * bw + (x - x0) as usize];
            if sp[3] < 0.5 {
                continue;
            }
            let alpha = if dist <= inner_r {
                1.0
            } else {
                let u = ((dist - inner_r) / (r_f - inner_r).max(1e-4)).clamp(0.0, 1.0);
                1.0 - u * u * (3.0 - 2.0 * u)
            };
            let dx_u = if wrap_x {
                x.rem_euclid(w) as u32
            } else {
                x.clamp(0, w - 1) as u32
            };
            let dst = img.pixel(dx_u, y as u32);
            let out = if dst[3] < 0.5 {
                [sp[0], sp[1], sp[2], 1.0]
            } else {
                [
                    dst[0] * (1.0 - alpha) + sp[0] * alpha,
                    dst[1] * (1.0 - alpha) + sp[1] * alpha,
                    dst[2] * (1.0 - alpha) + sp[2] * alpha,
                    1.0,
                ]
            };
            img.set_pixel(dx_u, y as u32, out);
        }
    }
}

/// Replays a list of normalized Clone Stamp strokes onto an image of any resolution (e.g. 16K/30K export).
pub fn apply_retouch_strokes(
    img: &mut LinearImage,
    strokes: &[stitch_core::model::RetouchStroke],
) {
    let wf = img.width as f32;
    let hf = img.height as f32;
    for s in strokes {
        let feather = (1.0 - s.hardness).clamp(0.05, 0.95);
        apply_clone_stamp_dab_wrapped(
            img,
            s.src_uv[0] * wf,
            s.src_uv[1] * hf,
            s.dst_uv[0] * wf,
            s.dst_uv[1] * hf,
            (s.radius_u * wf).max(1.0),
            feather,
            s.wrap_x,
        );
    }
}

/// Upsamples/resamples a `u8` mask from `(sw, sh)` to `(dw, dh)` using nearest-neighbor lookup.
fn resample_mask_u8(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    if sw == dw && sh == dh && src.len() == (sw as usize * sh as usize) {
        return src.to_vec();
    }
    let mut dst = vec![0u8; (dw as usize) * (dh as usize)];
    if sw == 0 || sh == 0 || src.is_empty() {
        return dst;
    }
    for y in 0..dh {
        let sy = ((y as u64 * sh as u64) / dh.max(1) as u64).min(sh as u64 - 1) as usize;
        let srow = sy * sw as usize;
        let drow = y as usize * dw as usize;
        for x in 0..dw {
            let sx = ((x as u64 * sw as u64) / dw.max(1) as u64).min(sw as u64 - 1) as usize;
            dst[drow + x as usize] = src.get(srow + sx).copied().unwrap_or(0);
        }
    }
    dst
}

/// Replays all non-destructive post-stitch edits (Guided Gen Fill ops, Clone Stamp strokes, and
/// Manual Crop UV) onto a rendered 32-bit linear panorama (including 16K/30K exports).
pub fn apply_post_edits(
    img: &mut LinearImage,
    edits: &stitch_core::model::PostEditStack,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    mut on_progress: impl FnMut(f32, &str),
) {
    let is_cancelled = || {
        cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed))
    };
    for (gi, op) in edits.genfill_ops.iter().enumerate() {
        if is_cancelled() {
            return;
        }
        on_progress(
            0.05 + 0.65 * (gi as f32 / edits.genfill_ops.len().max(1) as f32),
            &format!("Replaying Guided Gen Fill {}/{} on export...", gi + 1, edits.genfill_ops.len()),
        );
        let smp = resample_mask_u8(&op.sample_mask, op.mask_width, op.mask_height, img.width, img.height);
        let fil = resample_mask_u8(&op.fill_mask, op.mask_width, op.mask_height, img.width, img.height);
        apply_guided_gen_fill_ex(img, &smp, &fil, op.wrap_x, cancel, |_, _| {});
    }
    if !edits.retouch_strokes.is_empty() && !is_cancelled() {
        on_progress(0.80, "Replaying Clone Stamp retouch strokes on export...");
        apply_retouch_strokes(img, &edits.retouch_strokes);
    }
    if let Some([u0, v0, u1, v1]) = edits.manual_crop_uv
        && !is_cancelled()
    {
        let x0 = (u0.clamp(0.0, 0.98) * img.width as f32).round() as u32;
        let y0 = (v0.clamp(0.0, 0.98) * img.height as f32).round() as u32;
        let x1 = (u1.clamp(0.02, 1.0) * img.width as f32).round() as u32;
        let y1 = (v1.clamp(0.02, 1.0) * img.height as f32).round() as u32;
        if x1 > x0 + 16 && y1 > y0 + 16 {
            on_progress(0.92, "Applying Manual Crop to export...");
            let cw = x1 - x0;
            let ch = y1 - y0;
            let pixels = img.crop_subrect(x0, y0, cw, ch);
            img.width = cw;
            img.height = ch;
            img.pixels = pixels;
        }
    }
}

/// Rotates all camera poses in world space by `(dyaw_deg, dpitch_deg, droll_deg)` so the user
/// can interactively center the sun (yaw) or straighten/level the horizon (pitch & roll).
pub fn rotate_project_views_ypr(
    project: &mut StitchProject,
    dyaw_deg: f64,
    dpitch_deg: f64,
    droll_deg: f64,
) {
    let q_delta = stitch_core::model::ypr_degrees_to_quaternion(dyaw_deg, dpitch_deg, droll_deg);
    for v in &mut project.views {
        v.pose.cam_to_world = q_delta * v.pose.cam_to_world;
    }
}

/// Extracts a distortion-free flat rectilinear view looking straight down (`is_zenith = false`, Nadir/tripod)
/// or straight up (`is_zenith = true`, Zenith/sky) from a 360° equirectangular panorama.
pub fn extract_pole_patch(
    equi: &LinearImage,
    is_zenith: bool,
    patch_size: u32,
    fov_deg: f32,
) -> LinearImage {
    let ps = patch_size.max(64);
    let mut out = LinearImage::new(ps, ps);
    let half_tan = (fov_deg.clamp(30.0, 140.0).to_radians() * 0.5).tan();
    let ew = equi.width as f32;
    let eh = equi.height as f32;
    let sign_y = if is_zenith { -1.0_f32 } else { 1.0_f32 };

    for py in 0..ps {
        let ny = ((py as f32 + 0.5) / ps as f32) * 2.0 - 1.0;
        for px in 0..ps {
            let nx = ((px as f32 + 0.5) / ps as f32) * 2.0 - 1.0;
            let rx = nx * half_tan;
            let rz = if is_zenith { ny * half_tan } else { -ny * half_tan };
            let ry = sign_y;
            let len = (rx * rx + ry * ry + rz * rz).sqrt();
            let dx = rx / len;
            let dy = ry / len;
            let dz = rz / len;

            let lon = dx.atan2(dz); // [-pi, pi]
            let lat = dy.clamp(-1.0, 1.0).asin(); // [-pi/2, pi/2]
            let u = ((lon / std::f32::consts::TAU) + 0.5).rem_euclid(1.0);
            let v = (lat / std::f32::consts::PI) + 0.5;
            let sx = (u * ew).rem_euclid(ew);
            let sy = (v * eh).clamp(0.0, eh - 1.001);
            out.set_pixel(px, py, sample_bilinear_wrap_x(equi, sx, sy));
        }
    }
    out
}

/// Re-injects a retouched flat rectilinear Nadir/Zenith patch seamlessly back into a 360° equirectangular
/// panorama with smooth radial edge feathering.
pub fn reinject_pole_patch(
    equi: &mut LinearImage,
    patch: &LinearImage,
    is_zenith: bool,
    fov_deg: f32,
) {
    let half_tan = (fov_deg.clamp(30.0, 140.0).to_radians() * 0.5).tan();
    let ew = equi.width;
    let eh = equi.height;
    let ps = patch.width as f32;
    let sign_y = if is_zenith { -1.0_f32 } else { 1.0_f32 };

    for y in 0..eh {
        let v = (y as f32 + 0.5) / eh as f32;
        let lat = (v - 0.5) * std::f32::consts::PI;
        let dy = lat.sin();
        // Only touch the matching hemisphere near the pole
        if dy * sign_y <= 0.05 {
            continue;
        }
        let cos_lat = lat.cos();
        for x in 0..ew {
            let u = (x as f32 + 0.5) / ew as f32;
            let lon = (u - 0.5) * std::f32::consts::TAU;
            let dx = cos_lat * lon.sin();
            let dz = cos_lat * lon.cos();

            let proj_x = (dx / (dy * sign_y)) / half_tan;
            let proj_z = (dz / (dy * sign_y)) / half_tan;
            let nx = proj_x;
            let ny = if is_zenith { proj_z } else { -proj_z };

            let r_inf = nx.abs().max(ny.abs());
            if r_inf >= 0.99 {
                continue;
            }
            let r_circ = (nx * nx + ny * ny).sqrt();
            if r_circ >= 0.98 {
                continue;
            }
            let alpha = if r_circ <= 0.80 {
                1.0_f32
            } else {
                let t = ((r_circ - 0.80) / 0.18).clamp(0.0, 1.0);
                1.0 - t * t * (3.0 - 2.0 * t)
            };
            let px = ((nx * 0.5 + 0.5) * ps).clamp(0.0, ps - 1.001);
            let py = ((ny * 0.5 + 0.5) * ps).clamp(0.0, ps - 1.001);
            let sp = sample_bilinear_wrap_x(patch, px, py);
            if sp[3] < 0.5 {
                continue;
            }
            let dst = equi.pixel(x, y);
            let out = if dst[3] < 0.5 {
                [sp[0], sp[1], sp[2], 1.0]
            } else {
                [
                    dst[0] * (1.0 - alpha) + sp[0] * alpha,
                    dst[1] * (1.0 - alpha) + sp[1] * alpha,
                    dst[2] * (1.0 - alpha) + sp[2] * alpha,
                    1.0,
                ]
            };
            equi.set_pixel(x, y, out);
        }
    }
}

pub(crate) fn sample_bilinear_wrap_x(img: &LinearImage, fx: f32, fy: f32) -> [f32; 4] {
    let w = img.width as i32;
    let h = img.height as i32;
    let x0 = fx.floor() as i32;
    let y0 = (fy.floor() as i32).clamp(0, h - 1);
    let x1 = (x0 + 1).rem_euclid(w);
    let y1 = (y0 + 1).min(h - 1);
    let x0w = x0.rem_euclid(w);
    let tx = fx - fx.floor();
    let ty = fy - fy.floor();
    let p00 = img.pixel(x0w as u32, y0 as u32);
    let p10 = img.pixel(x1 as u32, y0 as u32);
    let p01 = img.pixel(x0w as u32, y1 as u32);
    let p11 = img.pixel(x1 as u32, y1 as u32);
    let mut out = [0.0_f32; 4];
    for c in 0..4 {
        let top = p00[c] * (1.0 - tx) + p10[c] * tx;
        let bot = p01[c] * (1.0 - tx) + p11[c] * tx;
        out[c] = top * (1.0 - ty) + bot * ty;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hdr_bright_sun_disk_end_to_end_gpu_stitch() {
        // Synthesize 2 overlapping 32-bit HDR views (left & right, yaw = -18 deg and +18 deg)
        // containing a 60.0-linear-radiance solar disk directly in the overlap region!
        let (sw, sh) = (256u32, 256u32);
        let lens = CameraIntrinsics::rectilinear(sw, sh, 260.0);
        let poses = [
            ImagePose::from_ypr_radians(-0.30, 0.0, 0.0),
            ImagePose::from_ypr_radians(0.30, 0.0, 0.0),
        ];
        let sun_dir = Vector3::new(0.0, -0.05, 1.0).normalize();

        let render_synth = |pose: &ImagePose| -> LinearImage {
            let mut img = LinearImage::new(sw, sh);
            for y in 0..sh {
                for x in 0..sw {
                    let ray_c = lens.unproject_pixel(Vector2::new(x as f64 + 0.5, y as f64 + 0.5)).unwrap();
                    let ray_w = pose.cam_to_world * ray_c;
                    let ang = ray_w.dot(&sun_dir).clamp(-1.0, 1.0).acos();
                    let rgb = if ang < 0.06 {
                        [60.0_f32, 55.0, 48.0, 1.0]
                    } else {
                        [0.18_f32, 0.35, 0.72, 1.0]
                    };
                    img.set_pixel(x, y, rgb);
                }
            }
            img
        };

        let gpu = GpuContext::new_blocking().unwrap();
        let warp_pipe = InverseWarpPipeline::new(&gpu.device);
        let mut lenses = BTreeMap::new();
        lenses.insert(0, lens.clone());
        let assets: Vec<ViewAsset> = poses
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let image = render_synth(p);
                ViewAsset {
                    label: format!("hdr_{i}"),
                    paths: vec![],
                    exif: ExifMetadata::default(),
                    image,
                    thumb_dims: (1, 1),
                    thumb_rgba8: vec![0; 4],
                }
            })
            .collect();
        let views: Vec<PanoramaView> = poses
            .iter()
            .enumerate()
            .map(|(i, p)| PanoramaView {
                id: i as u32,
                lens_id: 0,
                pose: p.clone(),
                brackets: vec![],
                merged_cache_path: None,
                enabled: true,
            })
            .collect();

        let mut session = StitchSession {
            assets,
            project: StitchProject {
                version: 1,
                lenses,
                views,
                control_points: vec![],
                output: OutputSpec {
                    width: 512,
                    height: 256,
                    projection: OutputProjection::Equirectangular,
                    fov_deg: [360.0, 180.0],
                    tile_size: 256,
                    pyramid_levels: 4,
                    output_path: PathBuf::from("hdr.exr"),
                },
                post_edits: Default::default(),
            },
            align_summary: None,
            seam_dims: (0, 0),
            seam_labels: vec![],
            gpu,
            warp_pipe,
        };

        session.solve_exposure_and_seams(false, 16.0, |_, _| {}).unwrap();
        let rendered = session
            .render_tiled_linear(
                &RenderOptions {
                    width: 512,
                    height: 256,
                    projection: OutputProjection::Equirectangular,
                    fov_deg: [360.0, 180.0],
                    tile_size: 256,
                    pyramid_levels: 4,
                    bright_source_start: 16.0,
                    bright_source_full: 64.0,
                    crop_valid: false,
                    crop_fill_mode: CropFillMode::FullCanvas,
                },
                |_, _| {},
            )
            .unwrap();

        // Peak radiance in the stitched 32-bit float panorama must preserve the ~60.0 sun disk!
        let max_r = rendered.pixels.iter().map(|p| p[0]).fold(0.0_f32, f32::max);
        assert!(max_r > 50.0, "Expected sun peak > 50.0 linear, got {max_r}");
        // No negative Laplacian ringing halos anywhere
        let min_r = rendered.pixels.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        assert!(min_r >= 0.0, "Negative halo detected: {min_r}");
    }

    #[test]
    fn test_clone_stamp_360_wrap_and_post_edit_replay() {
        let mut img = LinearImage::new(128, 64);
        for y in 0..64 {
            for x in 0..128 {
                let c = if x > 50 && x < 78 {
                    [0.9_f32, 0.2, 0.1, 1.0]
                } else {
                    [0.1_f32, 0.3, 0.8, 1.0]
                };
                img.set_pixel(x, y, c);
            }
        }
        let edits = stitch_core::model::PostEditStack {
            retouch_strokes: vec![stitch_core::model::RetouchStroke {
                src_uv: [0.5, 0.5],
                dst_uv: [0.01, 0.5],
                radius_u: 0.06,
                hardness: 0.9,
                wrap_x: true,
            }],
            genfill_ops: vec![],
            manual_crop_uv: Some([0.0, 0.25, 1.0, 0.75]),
        };
        apply_post_edits(&mut img, &edits, None, |_, _| {});
        // Manual crop should halve the height (64 -> 32)
        assert_eq!(img.width, 128);
        assert_eq!(img.height, 32);
        // 360° wrap around x=0 should have painted the right edge (x=127) with red (~0.9)!
        let wrapped = img.pixel(127, 16);
        assert!(wrapped[0] > 0.7, "Expected 360 wrap at x=127, got {wrapped:?}");
    }

    #[test]
    fn test_nadir_pole_extract_and_reinject_roundtrip() {
        let mut equi = LinearImage::new(256, 128);
        for p in &mut equi.pixels {
            *p = [0.2, 0.4, 0.6, 1.0];
        }
        let mut patch = extract_pole_patch(&equi, false, 128, 110.0);
        assert_eq!(patch.width, 128);
        // Paint center of nadir patch green (simulating tripod removal)
        for p in &mut patch.pixels {
            *p = [0.1, 0.85, 0.2, 1.0];
        }
        reinject_pole_patch(&mut equi, &patch, false, 110.0);
        // Bottom row (nadir pole) must now be green!
        let nadir_px = equi.pixel(128, 127);
        assert!(nadir_px[1] > 0.75 && nadir_px[0] < 0.2, "nadir={nadir_px:?}");
        // Equator row must remain untouched blue!
        let eq_px = equi.pixel(128, 64);
        assert!(eq_px[2] > 0.55, "equator={eq_px:?}");
    }

    #[test]
    fn test_ci_6_view_360_hdri_align_and_exr_golden() {
        // CI Golden-Output End-to-End Test:
        // 6-view 360° ring (60° yaw spacing) with deterministic multi-frequency landmarks + 45.0-linear sun disk
        // -> full DoG/RootSIFT -> Spherical RANSAC -> 2-Stage BA -> Seams -> GPU Tiled Render -> EXR roundtrip.
        let (sw, sh) = (480u32, 480u32);
        let lens = CameraIntrinsics::rectilinear(sw, sh, 220.0); // ~95° HFOV -> ~35° rich overlap between adjacent 60° views
        let sun_dir = Vector3::new(0.25, -0.18, 0.95).normalize();

        // Generate 300 deterministic non-repeating 3D Gaussian landmarks around the sphere
        // so DoG/RootSIFT produces unique descriptors (unlike periodic sine waves which fail Lowe's ratio test).
        let mut rng: u64 = 0x5EED_C0DE_1234_5678;
        let mut next_f = || -> f64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let mut blobs: Vec<(Vector3<f64>, f64, f64, [f32; 3])> = Vec::with_capacity(650);
        for _ in 0..650 {
            let lon = (next_f() - 0.5) * std::f64::consts::TAU;
            let lat = (next_f() - 0.5) * 1.1;
            let (sl, cl) = lat.sin_cos();
            let dir = Vector3::new(cl * lon.sin(), sl, cl * lon.cos()).normalize();
            let inv_sigma2 = 1.0 / (0.008 + next_f() * 0.026).powi(2);
            let amp = 0.25 + next_f() * 0.70;
            let col = [
                (0.2 + 0.8 * next_f()) as f32,
                (0.2 + 0.8 * next_f()) as f32,
                (0.2 + 0.8 * next_f()) as f32,
            ];
            blobs.push((dir, inv_sigma2, amp, col));
        }

        let world_radiance = |d: Vector3<f64>| -> [f32; 4] {
            let ang = d.dot(&sun_dir).clamp(-1.0, 1.0).acos();
            if ang < 0.045 {
                return [45.0, 42.0, 36.0, 1.0];
            }
            let mut r = 0.08_f32;
            let mut g = 0.14_f32;
            let mut b = 0.24_f32;
            for &(bdir, inv_s2, amp, col) in &blobs {
                let dot = d.dot(&bdir);
                if dot > 0.96 {
                    let d2 = (2.0 * (1.0 - dot)).max(0.0);
                    let w = ((-0.5 * d2 * inv_s2).exp() * amp) as f32;
                    r += w * col[0];
                    g += w * col[1];
                    b += w * col[2];
                }
            }
            [r.min(1.5), g.min(1.5), b.min(1.5), 1.0]
        };

        let mut assets = Vec::new();
        let mut views = Vec::new();
        for i in 0..6usize {
            let yaw = (i as f64) * (std::f64::consts::TAU / 6.0);
            let true_pose = ImagePose::from_ypr_radians(yaw, 0.0, 0.0);
            let mut img = LinearImage::new(sw, sh);
            for y in 0..sh {
                for x in 0..sw {
                    let ray_c = lens
                        .unproject_pixel(Vector2::new(x as f64 + 0.5, y as f64 + 0.5))
                        .unwrap();
                    let ray_w = true_pose.cam_to_world * ray_c;
                    img.set_pixel(x, y, world_radiance(ray_w));
                }
            }
            assets.push(ViewAsset {
                label: format!("ring_{i}"),
                paths: vec![],
                exif: ExifMetadata::default(),
                image: img,
                thumb_dims: (1, 1),
                thumb_rgba8: vec![0; 4],
            });
            // Start all views at identity pose so alignment must solve the full 360° ring
            views.push(PanoramaView {
                id: i as u32,
                lens_id: 0,
                pose: ImagePose::default(),
                brackets: vec![],
                merged_cache_path: None,
                enabled: true,
            });
        }

        let gpu = GpuContext::new_blocking().unwrap();
        let warp_pipe = InverseWarpPipeline::new(&gpu.device);
        let mut lenses = BTreeMap::new();
        lenses.insert(0, lens);

        let mut session = StitchSession {
            assets,
            project: StitchProject {
                version: 1,
                lenses,
                views,
                control_points: vec![],
                output: OutputSpec {
                    width: 1024,
                    height: 512,
                    projection: OutputProjection::Equirectangular,
                    fov_deg: [360.0, 180.0],
                    tile_size: 512,
                    pyramid_levels: 4,
                    output_path: PathBuf::from("ci_golden.exr"),
                },
                post_edits: Default::default(),
            },
            align_summary: None,
            seam_dims: (0, 0),
            seam_labels: vec![],
            gpu,
            warp_pipe,
        };

        // 1. Verify transactional cancel rolls back cleanly
        let cancelled = std::sync::atomic::AtomicBool::new(true);
        let cancel_res = session.align_and_optimize_cancellable(
            &AlignOptions::default(),
            Some(&cancelled),
            |_, _| {},
        );
        assert!(cancel_res.is_err(), "Pre-cancelled align must return Err");
        assert!(
            session.project.control_points.is_empty(),
            "Transactional rollback must leave project untouched"
        );

        // 2. Full end-to-end 6-view 360° alignment
        let summary = session
            .align_and_optimize(&AlignOptions::default(), |_, _| {})
            .expect("6-view 360° align failed");
        assert_eq!(summary.connected_views, 6, "All 6 views must connect");
        assert!(
            summary.final_rms_px < 2.5,
            "Expected tight RMS < 2.5 px, got {}",
            summary.final_rms_px
        );

        // 3. Seams + GPU tiled render + 32-bit EXR disk roundtrip
        session
            .solve_exposure_and_seams(false, 16.0, |_, _| {})
            .expect("Seam solve failed");
        let rendered = session
            .render_tiled_linear(
                &RenderOptions {
                    width: 1024,
                    height: 512,
                    projection: OutputProjection::Equirectangular,
                    fov_deg: [360.0, 180.0],
                    tile_size: 512,
                    pyramid_levels: 4,
                    bright_source_start: 16.0,
                    bright_source_full: 64.0,
                    crop_valid: false,
                    crop_fill_mode: CropFillMode::FullCanvas,
                },
                |_, _| {},
            )
            .expect("GPU tiled render failed");

        let tmp_exr = std::env::temp_dir().join("rustorama_ci_6view_golden.exr");
        stitch_io::write_exr_rgba32f(&tmp_exr, &rendered).expect("EXR write failed");
        let loaded = stitch_io::load_linear_image(&tmp_exr).expect("EXR read failed");
        let _ = std::fs::remove_file(&tmp_exr);

        assert_eq!((loaded.width, loaded.height), (1024, 512));
        let mut max_r = 0.0_f32;
        for p in &loaded.pixels {
            assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
            assert!(p[0] >= 0.0 && p[1] >= 0.0 && p[2] >= 0.0);
            max_r = max_r.max(p[0]);
        }
        assert!(
            max_r > 30.0,
            "Expected unclipped 32-bit HDR sun peak > 30.0 linear in EXR golden output, got {max_r}"
        );
    }
}
