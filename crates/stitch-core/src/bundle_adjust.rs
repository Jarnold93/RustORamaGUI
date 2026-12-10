//! Pure-Rust Sparse Schur-Complement Levenberg-Marquardt Bundle Adjustment
//! with analytic SO(3) pose Jacobians and Implicit Function Theorem Brown-Conrady intrinsic Jacobians.

use crate::model::{
    CameraIntrinsics, ControlPoint, ControlPointKind, LensId, LensProjection, StitchProject, ViewId,
};
use faer::linalg::solvers::Solve;
use faer::Mat;
use nalgebra::{Matrix2, Matrix3, SMatrix, UnitQuaternion, Vector2, Vector3};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;

/// Number of intrinsic parameters optimized per lens: `[f, cx_off, cy_off, a, b, c, p1, p2]`.
const INTRINSIC_DIM: usize = 8;
const POSE_DIM: usize = 3;

type Mat3 = Matrix3<f64>;
type Vec3 = Vector3<f64>;
type Mat3x8 = SMatrix<f64, 3, INTRINSIC_DIM>;

#[derive(Debug, Error)]
pub enum BundleAdjustError {
    #[error("Project requires at least 1 enabled view and 1 control point")]
    InsufficientData,
    #[error("View {0} references missing LensId {1}")]
    MissingLens(ViewId, LensId),
    #[error("Control point references disabled or unknown ViewId {0}")]
    InvalidControlPointView(ViewId),
    #[error("Reduced Schur complement matrix failed Cholesky factorization at lambda={0:.3e} — try adding manual tie-points or disabling principal-point optimization")]
    SingularSystem(f64),
    #[error("Bundle adjustment cancelled by user")]
    Cancelled,
}

/// Mask controlling which shared lens parameters float during optimization.
#[derive(Debug, Clone, Copy)]
pub struct IntrinsicLockMask {
    pub optimize_focal: bool,
    pub optimize_principal: bool,
    pub optimize_radial: [bool; 3],
    pub optimize_tangential: bool,
}

impl Default for IntrinsicLockMask {
    fn default() -> Self {
        Self {
            optimize_focal: true,
            optimize_principal: true,
            optimize_radial: [true, true, true],
            optimize_tangential: false,
        }
    }
}

impl IntrinsicLockMask {
    #[inline]
    fn active_flags(&self) -> [bool; INTRINSIC_DIM] {
        [
            self.optimize_focal,
            self.optimize_principal,
            self.optimize_principal,
            self.optimize_radial[0],
            self.optimize_radial[1],
            self.optimize_radial[2],
            self.optimize_tangential,
            self.optimize_tangential,
        ]
    }
}

#[derive(Debug, Clone)]
pub struct SolverConfig {
    pub max_iterations: usize,
    pub initial_lambda: f64,
    /// Huber robust loss threshold in equivalent pixels.
    pub huber_delta_px: f64,
    pub gradient_tol: f64,
    pub step_tol: f64,
    pub cost_rel_tol: f64,
    pub intrinsic_mask: IntrinsicLockMask,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            max_iterations: 50,
            initial_lambda: 1e-3,
            huber_delta_px: 1.5,
            gradient_tol: 1e-8,
            step_tol: 1e-8,
            cost_rel_tol: 1e-7,
            intrinsic_mask: IntrinsicLockMask::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BundleAdjustReport {
    pub iterations: usize,
    pub initial_rms_px: f64,
    pub final_rms_px: f64,
    pub final_lambda: f64,
    pub converged: bool,
}

/// Skew-symmetric cross-product matrix `[v]_x` such that `[v]_x * w == v.cross(&w)`.
#[inline]
fn skew(v: &Vec3) -> Mat3 {
    Mat3::new(
        0.0, -v.z, v.y, //
        v.z, 0.0, -v.x, //
        -v.y, v.x, 0.0,
    )
}

/// Exact SO(3) exponential map via Rodrigues' formula.
#[inline]
fn so3_exp(omega: &Vec3) -> UnitQuaternion<f64> {
    UnitQuaternion::from_scaled_axis(*omega)
}

/// Evaluates Huber IRLS weight `w(e)` and robustified half-squared cost `rho(||r||)` for residual norm `e`.
#[inline]
fn huber_loss_and_weight(norm: f64, delta: f64) -> (f64, f64) {
    if norm <= delta {
        (0.5 * norm * norm, 1.0)
    } else {
        let cost = delta * (norm - 0.5 * delta);
        let weight = delta / norm.max(1e-15);
        (cost, weight)
    }
}

/// Undistorts pixel `uv` into unit camera-space bearing ray AND computes the exact analytic 3x8 Jacobian
/// `d(ray_cam) / d(f, cx, cy, a, b, c, p1, p2)` via the Implicit Function Theorem on forward Brown-Conrady.
fn unproject_with_intrinsic_jacobian(lens: &CameraIntrinsics, uv: [f64; 2]) -> (Vec3, Mat3x8) {
    let r_norm = lens.half_minor_axis();
    let pp = lens.principal_point();
    let xd = (uv[0] - pp.x) / r_norm;
    let yd = (uv[1] - pp.y) / r_norm;

    let [a, b, c] = lens.radial_abc;
    let d = 1.0 - (a + b + c);
    let [p1, p2] = lens.tangential_p1p2;

    let mut xu = xd;
    let mut yu = yd;

    for _ in 0..8 {
        let r2 = xu * xu + yu * yu;
        let r = r2.sqrt();
        let poly = ((a * r + b) * r + c) * r + d;
        let dpoly_dr = (3.0 * a * r + 2.0 * b) * r + c;
        let dpoly_over_r = if r > 1e-12 { dpoly_dr / r } else { 0.0 };

        let fx = xu * poly + (2.0 * p1 * xu * yu + p2 * (r2 + 2.0 * xu * xu)) - xd;
        let fy = yu * poly + (p1 * (r2 + 2.0 * yu * yu) + 2.0 * p2 * xu * yu) - yd;

        if fx * fx + fy * fy < 1e-26 {
            break;
        }
        let j_dist = Matrix2::new(
            poly + xu * xu * dpoly_over_r + 2.0 * p1 * yu + 6.0 * p2 * xu,
            xu * yu * dpoly_over_r + 2.0 * p1 * xu + 2.0 * p2 * yu,
            xu * yu * dpoly_over_r + 2.0 * p1 * xu + 2.0 * p2 * yu,
            poly + yu * yu * dpoly_over_r + 6.0 * p1 * yu + 2.0 * p2 * xu,
        );
        if let Some(inv) = j_dist.try_inverse() {
            let step = inv * Vector2::new(fx, fy);
            xu -= step.x;
            yu -= step.y;
        } else {
            break;
        }
    }

    // Re-evaluate final D_xu Jacobian at converged (xu, yu) for Implicit Function Theorem.
    let r2 = xu * xu + yu * yu;
    let r = r2.sqrt();
    let poly = ((a * r + b) * r + c) * r + d;
    let dpoly_dr = (3.0 * a * r + 2.0 * b) * r + c;
    let dpoly_over_r = if r > 1e-12 { dpoly_dr / r } else { 0.0 };

    let j_dist = Matrix2::new(
        poly + xu * xu * dpoly_over_r + 2.0 * p1 * yu + 6.0 * p2 * xu,
        xu * yu * dpoly_over_r + 2.0 * p1 * xu + 2.0 * p2 * yu,
        xu * yu * dpoly_over_r + 2.0 * p1 * xu + 2.0 * p2 * yu,
        poly + yu * yu * dpoly_over_r + 6.0 * p1 * yu + 2.0 * p2 * xu,
    );
    let j_dist_inv = j_dist.try_inverse().unwrap_or_else(Matrix2::identity);

    let mut dxu_dtheta = SMatrix::<f64, 2, INTRINSIC_DIM>::zeros();

    let inv_rnorm = 1.0 / r_norm;
    let d_dcx = j_dist_inv * Vector2::new(-inv_rnorm, 0.0);
    let d_dcy = j_dist_inv * Vector2::new(0.0, -inv_rnorm);
    dxu_dtheta.set_column(1, &d_dcx);
    dxu_dtheta.set_column(2, &d_dcy);

    let xu_vec = Vector2::new(xu, yu);
    dxu_dtheta.set_column(3, &(-j_dist_inv * (xu_vec * (r * r2 - 1.0))));
    dxu_dtheta.set_column(4, &(-j_dist_inv * (xu_vec * (r2 - 1.0))));
    dxu_dtheta.set_column(5, &(-j_dist_inv * (xu_vec * (r - 1.0))));

    let dd_dp1 = Vector2::new(2.0 * xu * yu, r2 + 2.0 * yu * yu);
    let dd_dp2 = Vector2::new(r2 + 2.0 * xu * xu, 2.0 * xu * yu);
    dxu_dtheta.set_column(6, &(-j_dist_inv * dd_dp1));
    dxu_dtheta.set_column(7, &(-j_dist_inv * dd_dp2));

    let f = lens.focal_px;
    let alpha = r_norm / f;

    match lens.projection {
        LensProjection::Rectilinear => {
            let tx = xu * alpha;
            let ty = yu * alpha;
            let unnorm = Vec3::new(tx, ty, 1.0);
            let norm = unnorm.norm();
            let g = unnorm / norm;

            let proj_s2 = (Mat3::identity() - g * g.transpose()) / norm;
            let dv_dxu = SMatrix::<f64, 3, 2>::new(alpha, 0.0, 0.0, alpha, 0.0, 0.0);
            let mut dg_dtheta = proj_s2 * (dv_dxu * dxu_dtheta);

            let dv_df = Vec3::new(-tx / f, -ty / f, 0.0);
            dg_dtheta.set_column(0, &(proj_s2 * dv_df));
            (g, dg_dtheta)
        }
        LensProjection::EquidistantFisheye => {
            let theta = r * alpha;
            let (sin_t, cos_t) = theta.sin_cos();
            let sinc = if r > 1e-12 { sin_t / r } else { alpha };
            let g = Vec3::new(sinc * xu, sinc * yu, cos_t);

            let dsinc_dr_over_r = if r > 1e-9 {
                (alpha * cos_t * r - sin_t) / (r2 * r)
            } else {
                -alpha.powi(3) / 3.0
            };
            let dz_dr_over_r = if r > 1e-12 {
                -alpha * sin_t / r
            } else {
                -alpha * alpha
            };

            let dg_dxu = SMatrix::<f64, 3, 2>::new(
                sinc + xu * xu * dsinc_dr_over_r,
                xu * yu * dsinc_dr_over_r,
                xu * yu * dsinc_dr_over_r,
                sinc + yu * yu * dsinc_dr_over_r,
                xu * dz_dr_over_r,
                yu * dz_dr_over_r,
            );
            let mut dg_dtheta = dg_dxu * dxu_dtheta;

            let dtheta_df = -theta / f;
            let dir_x = if r > 1e-12 { xu / r } else { 0.0 };
            let dir_y = if r > 1e-12 { yu / r } else { 0.0 };
            let dg_df = Vec3::new(
                cos_t * dir_x * dtheta_df,
                cos_t * dir_y * dtheta_df,
                -sin_t * dtheta_df,
            );
            dg_dtheta.set_column(0, &dg_df);
            (g, dg_dtheta)
        }
        LensProjection::EquisolidFisheye | LensProjection::StereographicFisheye => {
            // Central-difference fallback for equisolid / stereographic fisheye models.
            let g0 = lens
                .unproject_pixel(Vector2::new(uv[0], uv[1]))
                .unwrap_or_else(Vec3::z);
            let steps = [1e-2, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6];
            let mut dg_dtheta = Mat3x8::zeros();
            for col in 0..INTRINSIC_DIM {
                let eps = steps[col];
                let eval = |sign: f64| {
                    let mut l = lens.clone();
                    match col {
                        0 => l.focal_px += sign * eps,
                        1 => l.principal_offset_px[0] += sign * eps,
                        2 => l.principal_offset_px[1] += sign * eps,
                        3 => l.radial_abc[0] += sign * eps,
                        4 => l.radial_abc[1] += sign * eps,
                        5 => l.radial_abc[2] += sign * eps,
                        6 => l.tangential_p1p2[0] += sign * eps,
                        7 => l.tangential_p1p2[1] += sign * eps,
                        _ => unreachable!(),
                    }
                    l.unproject_pixel(Vector2::new(uv[0], uv[1]))
                        .unwrap_or_else(Vec3::z)
                };
                dg_dtheta.set_column(col, &((eval(1.0) - eval(-1.0)) / (2.0 * eps)));
            }
            (g0, dg_dtheta)
        }
    }
}

struct LinearizedObservation {
    view_a_idx: usize,
    view_b_idx: usize,
    lens_a_idx: usize,
    lens_b_idx: usize,
    robust_cost: f64,
    raw_sq_err: f64,
    r_w: Vec3,
    j_pose_a: Mat3,
    j_pose_b: Mat3,
    j_lens_a: Mat3x8,
    j_lens_b: Mat3x8,
}

/// Runs global sparse Schur-complement Levenberg-Marquardt bundle adjustment in-place on `project`.
pub fn solve_bundle_adjustment(
    project: &mut StitchProject,
    config: &SolverConfig,
) -> Result<BundleAdjustReport, BundleAdjustError> {
    solve_bundle_adjustment_with_cancel(project, config, None)
}

/// Sparse Schur-Complement Levenberg-Marquardt Bundle Adjustment with cooperative cancellation
/// checked on every LM iteration.
pub fn solve_bundle_adjustment_with_cancel(
    project: &mut StitchProject,
    config: &SolverConfig,
    cancel: Option<&AtomicBool>,
) -> Result<BundleAdjustReport, BundleAdjustError> {
    let active_view_indices: Vec<usize> = project
        .views
        .iter()
        .enumerate()
        .filter_map(|(idx, v)| v.enabled.then_some(idx))
        .collect();

    if active_view_indices.is_empty() || project.control_points.is_empty() {
        return Err(BundleAdjustError::InsufficientData);
    }

    let mut view_id_to_dense = BTreeMap::<ViewId, usize>::new();
    let mut lens_id_to_dense = BTreeMap::<LensId, usize>::new();
    let mut dense_lens_ids = Vec::<LensId>::new();

    for (dense_v, &proj_idx) in active_view_indices.iter().enumerate() {
        let view = &project.views[proj_idx];
        view_id_to_dense.insert(view.id, dense_v);
        if !project.lenses.contains_key(&view.lens_id) {
            return Err(BundleAdjustError::MissingLens(view.id, view.lens_id));
        }
        lens_id_to_dense.entry(view.lens_id).or_insert_with(|| {
            let idx = dense_lens_ids.len();
            dense_lens_ids.push(view.lens_id);
            idx
        });
    }

    let control_points: Vec<ControlPoint> = project.control_points.clone();
    for cp in &control_points {
        if !view_id_to_dense.contains_key(&cp.view_a) {
            return Err(BundleAdjustError::InvalidControlPointView(cp.view_a));
        }
        if !view_id_to_dense.contains_key(&cp.view_b) {
            return Err(BundleAdjustError::InvalidControlPointView(cp.view_b));
        }
    }

    let has_leveling_lines = control_points
        .iter()
        .any(|cp| cp.kind != ControlPointKind::Normal);

    let num_views = active_view_indices.len();
    let num_lenses = dense_lens_ids.len();
    let pose_sys_dim = num_views * POSE_DIM;
    let active_flags = config.intrinsic_mask.active_flags();

    let mut poses: Vec<UnitQuaternion<f64>> = active_view_indices
        .iter()
        .map(|&idx| project.views[idx].pose.cam_to_world)
        .collect();
    let mut lenses: Vec<CameraIntrinsics> = dense_lens_ids
        .iter()
        .map(|id| project.lenses[id].clone())
        .collect();
    let view_to_lens: Vec<usize> = active_view_indices
        .iter()
        .map(|&idx| lens_id_to_dense[&project.views[idx].lens_id])
        .collect();

    let evaluate_observations =
        |curr_poses: &[UnitQuaternion<f64>],
         curr_lenses: &[CameraIntrinsics]|
         -> Vec<LinearizedObservation> {
            control_points
                .par_iter()
                .map(|cp| {
                    let va = view_id_to_dense[&cp.view_a];
                    let vb = view_id_to_dense[&cp.view_b];
                    let la = view_to_lens[va];
                    let lb = view_to_lens[vb];

                    let lens_a = &curr_lenses[la];
                    let lens_b = &curr_lenses[lb];

                    let (ga, mut dga_dtheta) = unproject_with_intrinsic_jacobian(lens_a, cp.uv_a);
                    let (gb, mut dgb_dtheta) = unproject_with_intrinsic_jacobian(lens_b, cp.uv_b);

                    for col in 0..INTRINSIC_DIM {
                        if !active_flags[col] {
                            dga_dtheta.fill_column(col, 0.0);
                            dgb_dtheta.fill_column(col, 0.0);
                        }
                    }

                    let ra = curr_poses[va].to_rotation_matrix().into_inner();
                    let rb = curr_poses[vb].to_rotation_matrix().into_inner();
                    let wa = ra * ga;
                    let wb = rb * gb;

                    let f_bar = (lens_a.focal_px * lens_b.focal_px).sqrt();
                    let cp_w_sqrt = cp.weight.max(0.0).sqrt();

                    match cp.kind {
                        ControlPointKind::Normal => {
                            let r_px = f_bar * (wa - wb);
                            let err_norm = r_px.norm();
                            let (huber_cost, irls_w) =
                                huber_loss_and_weight(err_norm, config.huber_delta_px);

                            let total_w_sqrt = cp_w_sqrt * irls_w.sqrt();
                            let scale = total_w_sqrt * f_bar;

                            let j_pose_a = -scale * (ra * skew(&ga));
                            let j_pose_b = scale * (rb * skew(&gb));
                            let j_lens_a = scale * (ra * dga_dtheta);
                            let j_lens_b = -scale * (rb * dgb_dtheta);

                            LinearizedObservation {
                                view_a_idx: va,
                                view_b_idx: vb,
                                lens_a_idx: la,
                                lens_b_idx: lb,
                                robust_cost: cp.weight * huber_cost,
                                raw_sq_err: err_norm * err_norm,
                                r_w: total_w_sqrt * r_px,
                                j_pose_a,
                                j_pose_b,
                                j_lens_a,
                                j_lens_b,
                            }
                        }
                        ControlPointKind::HorizontalLine => {
                            let res_scalar = f_bar * (wa.y - wb.y);
                            let err_norm = res_scalar.abs();
                            let (huber_cost, irls_w) =
                                huber_loss_and_weight(err_norm, config.huber_delta_px);
                            let total_w_sqrt = cp_w_sqrt * irls_w.sqrt();
                            let scale = total_w_sqrt * f_bar;

                            let mut j_pa = Mat3::zeros();
                            let mut j_pb = Mat3::zeros();
                            let mut j_la = Mat3x8::zeros();
                            let mut j_lb = Mat3x8::zeros();

                            j_pa.set_row(0, &(-scale * (ra * skew(&ga)).row(1)));
                            j_pb.set_row(0, &(scale * (rb * skew(&gb)).row(1)));
                            j_la.set_row(0, &(scale * (ra * dga_dtheta).row(1)));
                            j_lb.set_row(0, &(-scale * (rb * dgb_dtheta).row(1)));

                            LinearizedObservation {
                                view_a_idx: va,
                                view_b_idx: vb,
                                lens_a_idx: la,
                                lens_b_idx: lb,
                                robust_cost: cp.weight * huber_cost,
                                raw_sq_err: err_norm * err_norm,
                                r_w: Vec3::new(total_w_sqrt * res_scalar, 0.0, 0.0),
                                j_pose_a: j_pa,
                                j_pose_b: j_pb,
                                j_lens_a: j_la,
                                j_lens_b: j_lb,
                            }
                        }
                        ControlPointKind::VerticalLine => {
                            let ha = (wa.x.hypot(wa.z)).max(1e-6);
                            let hb = (wb.x.hypot(wb.z)).max(1e-6);
                            let inv_hab = 1.0 / (ha * hb);
                            let cross_xz = wa.x * wb.z - wa.z * wb.x;
                            let res_scalar = f_bar * cross_xz * inv_hab;
                            let err_norm = res_scalar.abs();
                            let (huber_cost, irls_w) =
                                huber_loss_and_weight(err_norm, config.huber_delta_px);
                            let total_w_sqrt = cp_w_sqrt * irls_w.sqrt();
                            let scale = total_w_sqrt * f_bar * inv_hab;

                            let d_dwa = nalgebra::RowVector3::new(wb.z, 0.0, -wb.x);
                            let d_dwb = nalgebra::RowVector3::new(-wa.z, 0.0, wa.x);

                            let mut j_pa = Mat3::zeros();
                            let mut j_pb = Mat3::zeros();
                            let mut j_la = Mat3x8::zeros();
                            let mut j_lb = Mat3x8::zeros();

                            j_pa.set_row(0, &(-scale * (d_dwa * ra * skew(&ga))));
                            j_pb.set_row(0, &(scale * (d_dwb * rb * skew(&gb))));
                            j_la.set_row(0, &(scale * (d_dwa * ra * dga_dtheta)));
                            j_lb.set_row(0, &(scale * (d_dwb * rb * dgb_dtheta)));

                            LinearizedObservation {
                                view_a_idx: va,
                                view_b_idx: vb,
                                lens_a_idx: la,
                                lens_b_idx: lb,
                                robust_cost: cp.weight * huber_cost,
                                raw_sq_err: err_norm * err_norm,
                                r_w: Vec3::new(total_w_sqrt * res_scalar, 0.0, 0.0),
                                j_pose_a: j_pa,
                                j_pose_b: j_pb,
                                j_lens_a: j_la,
                                j_lens_b: j_lb,
                            }
                        }
                    }
                })
                .collect()
        };

    let mut obs = evaluate_observations(&poses, &lenses);
    let n_obs = control_points.len() as f64;
    let initial_rms_px = (obs.iter().map(|o| o.raw_sq_err).sum::<f64>() / n_obs).sqrt();
    let mut current_cost: f64 = obs.iter().map(|o| o.robust_cost).sum();

    let initial_focals: Vec<f64> = lenses.iter().map(|l| l.focal_px).collect();
    let mut lambda = config.initial_lambda;
    let mut nu = 2.0_f64;
    let mut converged = false;
    let mut iter_done = 0;

    for iter in 0..config.max_iterations {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(BundleAdjustError::Cancelled);
        }
        iter_done = iter + 1;

        let intrinsic_sys_dim = num_lenses * INTRINSIC_DIM;
        let mut u_mat = Mat::<f64>::zeros(intrinsic_sys_dim, intrinsic_sys_dim);
        let mut v_mat = Mat::<f64>::zeros(pose_sys_dim, pose_sys_dim);
        let mut w_mat = Mat::<f64>::zeros(intrinsic_sys_dim, pose_sys_dim);

        let mut g_theta = vec![0.0_f64; intrinsic_sys_dim];
        let mut g_omega = vec![0.0_f64; pose_sys_dim];

        for o in &obs {
            let pa_off = o.view_a_idx * POSE_DIM;
            let pb_off = o.view_b_idx * POSE_DIM;
            let la_off = o.lens_a_idx * INTRINSIC_DIM;
            let lb_off = o.lens_b_idx * INTRINSIC_DIM;

            let gpa = o.j_pose_a.transpose() * o.r_w;
            let gpb = o.j_pose_b.transpose() * o.r_w;
            let gla = o.j_lens_a.transpose() * o.r_w;
            let glb = o.j_lens_b.transpose() * o.r_w;

            for i in 0..POSE_DIM {
                g_omega[pa_off + i] += gpa[i];
                g_omega[pb_off + i] += gpb[i];
            }
            for i in 0..INTRINSIC_DIM {
                g_theta[la_off + i] += gla[i];
                g_theta[lb_off + i] += glb[i];
            }

            let v_aa = o.j_pose_a.transpose() * o.j_pose_a;
            let v_bb = o.j_pose_b.transpose() * o.j_pose_b;
            let v_ab = o.j_pose_a.transpose() * o.j_pose_b;
            for r in 0..POSE_DIM {
                for c in 0..POSE_DIM {
                    v_mat[(pa_off + r, pa_off + c)] += v_aa[(r, c)];
                    v_mat[(pb_off + r, pb_off + c)] += v_bb[(r, c)];
                    v_mat[(pa_off + r, pb_off + c)] += v_ab[(r, c)];
                    v_mat[(pb_off + c, pa_off + r)] += v_ab[(r, c)];
                }
            }

            let u_aa = o.j_lens_a.transpose() * o.j_lens_a;
            let u_bb = o.j_lens_b.transpose() * o.j_lens_b;
            let u_ab = o.j_lens_a.transpose() * o.j_lens_b;
            for r in 0..INTRINSIC_DIM {
                for c in 0..INTRINSIC_DIM {
                    u_mat[(la_off + r, la_off + c)] += u_aa[(r, c)];
                    u_mat[(lb_off + r, lb_off + c)] += u_bb[(r, c)];
                    u_mat[(la_off + r, lb_off + c)] += u_ab[(r, c)];
                    u_mat[(lb_off + c, la_off + r)] += u_ab[(r, c)];
                }
            }

            let w_la_pa = o.j_lens_a.transpose() * o.j_pose_a;
            let w_la_pb = o.j_lens_a.transpose() * o.j_pose_b;
            let w_lb_pa = o.j_lens_b.transpose() * o.j_pose_a;
            let w_lb_pb = o.j_lens_b.transpose() * o.j_pose_b;
            for r in 0..INTRINSIC_DIM {
                for c in 0..POSE_DIM {
                    w_mat[(la_off + r, pa_off + c)] += w_la_pa[(r, c)];
                    w_mat[(la_off + r, pb_off + c)] += w_la_pb[(r, c)];
                    w_mat[(lb_off + r, pa_off + c)] += w_lb_pa[(r, c)];
                    w_mat[(lb_off + r, pb_off + c)] += w_lb_pb[(r, c)];
                }
            }
        }

        let locked_pose_dofs: &[usize] = if has_leveling_lines { &[1] } else { &[0, 1, 2] };

        for &dof in locked_pose_dofs {
            g_omega[dof] = 0.0;
            for j in 0..pose_sys_dim {
                v_mat[(dof, j)] = 0.0;
                v_mat[(j, dof)] = 0.0;
            }
            v_mat[(dof, dof)] = 1.0;
            for i in 0..intrinsic_sys_dim {
                w_mat[(i, dof)] = 0.0;
            }
        }

        for l in 0..num_lenses {
            for k in 0..INTRINSIC_DIM {
                if !active_flags[k] {
                    let idx = l * INTRINSIC_DIM + k;
                    g_theta[idx] = 0.0;
                    for j in 0..intrinsic_sys_dim {
                        u_mat[(idx, j)] = 0.0;
                        u_mat[(j, idx)] = 0.0;
                    }
                    u_mat[(idx, idx)] = 1.0;
                }
            }
        }

        let max_grad = g_omega
            .iter()
            .chain(g_theta.iter())
            .fold(0.0_f64, |acc, &g| acc.max(g.abs()));
        if max_grad < config.gradient_tol {
            converged = true;
            break;
        }

        let mut step_accepted = false;
        for _lm_try in 0..10 {
            let mut u_damped = u_mat.clone();
            let mut v_damped = v_mat.clone();

            for i in 0..intrinsic_sys_dim {
                let diag = u_damped[(i, i)].max(1e-6);
                u_damped[(i, i)] += lambda * diag + 1e-9;
            }
            for i in 0..pose_sys_dim {
                let diag = v_damped[(i, i)].max(1e-6);
                v_damped[(i, i)] += lambda * diag + 1e-9;
            }

            let Ok(u_llt) = u_damped.llt(faer::Side::Lower) else {
                lambda *= nu;
                nu *= 2.0;
                continue;
            };

            let u_inv_w = u_llt.solve(&w_mat);
            let mut g_theta_col = Mat::<f64>::zeros(intrinsic_sys_dim, 1);
            for i in 0..intrinsic_sys_dim {
                g_theta_col[(i, 0)] = g_theta[i];
            }
            let u_inv_g_theta = u_llt.solve(&g_theta_col);

            let schur = &v_damped - w_mat.transpose() * &u_inv_w;

            let wt_uinv_gt = w_mat.transpose() * &u_inv_g_theta;
            let mut rhs_omega = Mat::<f64>::zeros(pose_sys_dim, 1);
            for i in 0..pose_sys_dim {
                rhs_omega[(i, 0)] = -(g_omega[i] - wt_uinv_gt[(i, 0)]);
            }

            let Ok(schur_llt) = schur.llt(faer::Side::Lower) else {
                lambda *= nu;
                nu *= 2.0;
                continue;
            };

            let delta_omega = schur_llt.solve(&rhs_omega);

            let w_domega = &w_mat * &delta_omega;
            let mut rhs_theta = Mat::<f64>::zeros(intrinsic_sys_dim, 1);
            for i in 0..intrinsic_sys_dim {
                rhs_theta[(i, 0)] = -(g_theta[i] + w_domega[(i, 0)]);
            }
            let delta_theta = u_llt.solve(&rhs_theta);

            let mut d_omega_vec = vec![0.0; pose_sys_dim];
            let mut d_theta_vec = vec![0.0; intrinsic_sys_dim];
            for i in 0..pose_sys_dim {
                d_omega_vec[i] = delta_omega[(i, 0)];
            }
            for &dof in locked_pose_dofs {
                d_omega_vec[dof] = 0.0;
            }
            for l in 0..num_lenses {
                for k in 0..INTRINSIC_DIM {
                    let idx = l * INTRINSIC_DIM + k;
                    d_theta_vec[idx] = if active_flags[k] {
                        delta_theta[(idx, 0)]
                    } else {
                        0.0
                    };
                }
            }

            let step_norm_sq: f64 = d_omega_vec
                .iter()
                .chain(d_theta_vec.iter())
                .map(|x| x * x)
                .sum();
            if step_norm_sq.sqrt() < config.step_tol {
                converged = true;
                step_accepted = true;
                break;
            }

            let candidate_poses: Vec<UnitQuaternion<f64>> = poses
                .iter()
                .enumerate()
                .map(|(v, q)| {
                    let dw = Vec3::new(
                        d_omega_vec[v * 3],
                        d_omega_vec[v * 3 + 1],
                        d_omega_vec[v * 3 + 2],
                    );
                    *q * so3_exp(&dw)
                })
                .collect();

            let mut valid_lenses = true;
            let candidate_lenses: Vec<CameraIntrinsics> = lenses
                .iter()
                .enumerate()
                .map(|(l, lens)| {
                    let off = l * INTRINSIC_DIM;
                    let mut next = lens.clone();
                    next.focal_px += d_theta_vec[off];
                    next.principal_offset_px[0] += d_theta_vec[off + 1];
                    next.principal_offset_px[1] += d_theta_vec[off + 2];
                    next.radial_abc[0] += d_theta_vec[off + 3];
                    next.radial_abc[1] += d_theta_vec[off + 4];
                    next.radial_abc[2] += d_theta_vec[off + 5];
                    next.tangential_p1p2[0] += d_theta_vec[off + 6];
                    next.tangential_p1p2[1] += d_theta_vec[off + 7];

                    let init_f = initial_focals[l].max(50.0);
                    let f_min = (init_f * 0.55).max(50.0);
                    let f_max = (init_f * 1.65).min(20_000.0);
                    if next.focal_px < f_min
                        || next.focal_px > f_max
                        || next.radial_abc.iter().any(|x| x.abs() > 0.85)
                    {
                        valid_lenses = false;
                    }
                    next
                })
                .collect();

            if !valid_lenses {
                lambda *= nu;
                nu *= 2.0;
                continue;
            }

            let mut pred_decrease = 0.0_f64;
            for i in 0..pose_sys_dim {
                let damp_diag = lambda * v_mat[(i, i)].max(1e-6) + 1e-9;
                pred_decrease += 0.5 * d_omega_vec[i] * (damp_diag * d_omega_vec[i] - g_omega[i]);
            }
            for i in 0..intrinsic_sys_dim {
                let damp_diag = lambda * u_mat[(i, i)].max(1e-6) + 1e-9;
                pred_decrease += 0.5 * d_theta_vec[i] * (damp_diag * d_theta_vec[i] - g_theta[i]);
            }

            let candidate_obs = evaluate_observations(&candidate_poses, &candidate_lenses);
            let candidate_cost: f64 = candidate_obs.iter().map(|o| o.robust_cost).sum();
            let actual_decrease = current_cost - candidate_cost;
            let rho = actual_decrease / pred_decrease.max(1e-18);

            if rho > 0.0 && actual_decrease >= 0.0 {
                let rel_drop = actual_decrease / current_cost.max(1e-12);
                poses = candidate_poses;
                lenses = candidate_lenses;
                obs = candidate_obs;
                current_cost = candidate_cost;

                let factor = (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
                lambda = (lambda * factor).max(1e-12);
                nu = 2.0;
                step_accepted = true;

                if rel_drop < config.cost_rel_tol {
                    converged = true;
                }
                break;
            } else {
                lambda *= nu;
                nu *= 2.0;
            }
        }

        if converged || !step_accepted {
            break;
        }
    }

    for (dense_v, &proj_idx) in active_view_indices.iter().enumerate() {
        project.views[proj_idx].pose.cam_to_world = poses[dense_v];
    }
    for (dense_l, &lens_id) in dense_lens_ids.iter().enumerate() {
        if let Some(target_lens) = project.lenses.get_mut(&lens_id) {
            *target_lens = lenses[dense_l].clone();
        }
    }

    let final_rms_px = (obs.iter().map(|o| o.raw_sq_err).sum::<f64>() / n_obs).sqrt();

    Ok(BundleAdjustReport {
        iterations: iter_done,
        initial_rms_px,
        final_rms_px,
        final_lambda: lambda,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ImagePose, OutputSpec, PanoramaView};
    use std::path::PathBuf;

    #[test]
    fn test_analytic_intrinsic_jacobian_matches_central_differences() {
        let lens = CameraIntrinsics {
            projection: LensProjection::Rectilinear,
            dimensions: [8640, 5760],
            focal_px: 4200.0,
            principal_offset_px: [14.5, -9.2],
            radial_abc: [0.012, -0.038, 0.015],
            tangential_p1p2: [0.0008, -0.0005],
            vignetting: [0.0; 3],
        };
        let uv = [1420.0, 980.0];
        let (_g0, j_analytic) = unproject_with_intrinsic_jacobian(&lens, uv);

        let steps = [1.0, 0.1, 0.1, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5];
        for col in 0..INTRINSIC_DIM {
            let eps = steps[col];
            let perturb = |sign: f64| {
                let mut l = lens.clone();
                match col {
                    0 => l.focal_px += sign * eps,
                    1 => l.principal_offset_px[0] += sign * eps,
                    2 => l.principal_offset_px[1] += sign * eps,
                    3 => l.radial_abc[0] += sign * eps,
                    4 => l.radial_abc[1] += sign * eps,
                    5 => l.radial_abc[2] += sign * eps,
                    6 => l.tangential_p1p2[0] += sign * eps,
                    7 => l.tangential_p1p2[1] += sign * eps,
                    _ => unreachable!(),
                }
                unproject_with_intrinsic_jacobian(&l, uv).0
            };
            let j_fd = (perturb(1.0) - perturb(-1.0)) / (2.0 * eps);
            let diff = (j_analytic.column(col) - j_fd).norm();
            assert!(
                diff < 1e-8,
                "Column {col} mismatch: analytic={:?}, fd={:?}, diff={diff:e}",
                j_analytic.column(col),
                j_fd
            );
        }
    }

    #[test]
    fn test_synthetic_6_view_ring_convergence() {
        let true_lens = CameraIntrinsics {
            projection: LensProjection::Rectilinear,
            dimensions: [6000, 4000],
            focal_px: 3100.0,
            principal_offset_px: [12.0, -8.0],
            radial_abc: [0.008, -0.042, 0.011],
            tangential_p1p2: [0.0, 0.0],
            vignetting: [0.0; 3],
        };

        let true_poses: Vec<ImagePose> = (0..6)
            .map(|i| {
                ImagePose::from_ypr_radians(
                    (i as f64) * std::f64::consts::FRAC_PI_3,
                    0.03 * ((i as f64).sin()),
                    -0.02 * ((i as f64).cos()),
                )
            })
            .collect();

        let mut control_points = Vec::new();
        for i in 0..6 {
            let j = (i + 1) % 6;
            let mid_yaw = (i as f64 + 0.5) * std::f64::consts::FRAC_PI_3;
            let r_w2ca = true_poses[i].world_to_cam_matrix();
            let r_w2cb = true_poses[j].world_to_cam_matrix();

            for lat_idx in -4..=4 {
                for lon_off in -3..=3 {
                    let lon = mid_yaw + (lon_off as f64) * 0.06;
                    let lat = (lat_idx as f64) * 0.11;
                    let ray_w = Vec3::new(lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos());
                    if let (Some(uva), Some(uvb)) = (
                        true_lens.project_ray(&(r_w2ca * ray_w)),
                        true_lens.project_ray(&(r_w2cb * ray_w)),
                    ) {
                        control_points.push(ControlPoint {
                            view_a: i as u32,
                            view_b: j as u32,
                            uv_a: [uva.x, uva.y],
                            uv_b: [uvb.x, uvb.y],
                            weight: 1.0,
                            kind: ControlPointKind::Normal,
                        });
                    }
                }
            }
        }

        let mut init_lenses = BTreeMap::new();
        init_lenses.insert(
            0,
            CameraIntrinsics {
                focal_px: 3290.0,
                principal_offset_px: [0.0, 0.0],
                radial_abc: [0.0, 0.0, 0.0],
                ..true_lens.clone()
            },
        );

        let views: Vec<PanoramaView> = true_poses
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let noisy_pose = if i == 0 {
                    p.clone()
                } else {
                    let noise = so3_exp(&Vec3::new(
                        0.04 * ((i * 7) as f64).sin(),
                        -0.05 * ((i * 3) as f64).cos(),
                        0.03 * ((i * 5) as f64).sin(),
                    ));
                    ImagePose {
                        cam_to_world: p.cam_to_world * noise,
                        ..p.clone()
                    }
                };
                PanoramaView {
                    id: i as u32,
                    lens_id: 0,
                    pose: noisy_pose,
                    brackets: vec![],
                    merged_cache_path: None,
                    enabled: true,
                }
            })
            .collect();

        let mut project = StitchProject {
            version: 1,
            lenses: init_lenses,
            views,
            control_points,
            output: OutputSpec {
                width: 16384,
                height: 8192,
                projection: crate::model::OutputProjection::Equirectangular,
                fov_deg: [360.0, 180.0],
                tile_size: 2048,
                pyramid_levels: 6,
                output_path: PathBuf::from("out.exr"),
            },
            post_edits: Default::default(),
        };

        let report = solve_bundle_adjustment(&mut project, &SolverConfig::default()).unwrap();
        assert!(report.converged, "Report: {report:?}");
        assert!(
            report.final_rms_px < 1e-5,
            "Final RMS too high: {}",
            report.final_rms_px
        );

        let solved_lens = &project.lenses[&0];
        assert!((solved_lens.focal_px - true_lens.focal_px).abs() < 1e-2);
        assert!((solved_lens.radial_abc[1] - true_lens.radial_abc[1]).abs() < 1e-4);
    }
}
