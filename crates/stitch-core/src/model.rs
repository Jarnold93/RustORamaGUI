//! Core data structures for Carbon panorama & HDRI stitching projects.

use nalgebra::{Matrix2, Matrix3, UnitQuaternion, Vector2, Vector3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

pub type LensId = u32;
pub type ViewId = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LensProjection {
    Rectilinear,
    EquidistantFisheye,
    EquisolidFisheye,
    StereographicFisheye,
}

/// Shared camera intrinsics across views captured with the same physical lens & focal setting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraIntrinsics {
    pub projection: LensProjection,
    /// Full sensor pixel dimensions (width, height).
    pub dimensions: [u32; 2],
    /// Focal length in pixels (`f_px = f_mm * width_px / sensor_width_mm`).
    pub focal_px: f64,
    /// Principal point offset from geometric image center `(cx_offset, cy_offset)` in pixels.
    pub principal_offset_px: [f64; 2],
    /// Radial Brown-Conrady polynomial distortion coefficients `[a, b, c]`.
    /// `r_d = r_u * (a*r_u^3 + b*r_u^2 + c*r_u + (1 - a - b - c))`, normalized by `min(w,h)/2`.
    pub radial_abc: [f64; 3],
    /// Tangential (decentering) Brown-Conrady coefficients `[p1, p2]`.
    pub tangential_p1p2: [f64; 2],
    /// Radial vignetting polynomial `[v1, v2, v3]`: `gain(r) = 1 + v1*r^2 + v2*r^4 + v3*r^6`.
    pub vignetting: [f64; 3],
}

impl CameraIntrinsics {
    pub fn rectilinear(width: u32, height: u32, focal_px: f64) -> Self {
        Self {
            projection: LensProjection::Rectilinear,
            dimensions: [width, height],
            focal_px,
            principal_offset_px: [0.0, 0.0],
            radial_abc: [0.0, 0.0, 0.0],
            tangential_p1p2: [0.0, 0.0],
            vignetting: [0.0, 0.0, 0.0],
        }
    }

    #[inline]
    pub fn half_minor_axis(&self) -> f64 {
        (self.dimensions[0].min(self.dimensions[1]) as f64) * 0.5
    }

    #[inline]
    pub fn principal_point(&self) -> Vector2<f64> {
        Vector2::new(
            (self.dimensions[0] as f64) * 0.5 + self.principal_offset_px[0],
            (self.dimensions[1] as f64) * 0.5 + self.principal_offset_px[1],
        )
    }

    /// Forward projection: Camera-space ray (+X right, +Y down, +Z forward) -> distorted sensor pixel.
    /// Returns `None` if ray lies behind the valid projection hemisphere.
    pub fn project_ray(&self, ray_cam: &Vector3<f64>) -> Option<Vector2<f64>> {
        let r_norm = self.half_minor_axis();
        let (xu, yu) = match self.projection {
            LensProjection::Rectilinear => {
                if ray_cam.z <= 1e-6 {
                    return None;
                }
                let scale = self.focal_px / (ray_cam.z * r_norm);
                (ray_cam.x * scale, ray_cam.y * scale)
            }
            LensProjection::EquidistantFisheye => {
                let rho = ray_cam.x.hypot(ray_cam.y);
                let theta = rho.atan2(ray_cam.z);
                let scale = if rho > 1e-12 {
                    (self.focal_px * theta) / (rho * r_norm)
                } else {
                    self.focal_px / r_norm
                };
                (ray_cam.x * scale, ray_cam.y * scale)
            }
            LensProjection::EquisolidFisheye => {
                let rho = ray_cam.x.hypot(ray_cam.y);
                let theta = rho.atan2(ray_cam.z);
                let scale = if rho > 1e-12 {
                    (2.0 * self.focal_px * (theta * 0.5).sin()) / (rho * r_norm)
                } else {
                    self.focal_px / r_norm
                };
                (ray_cam.x * scale, ray_cam.y * scale)
            }
            LensProjection::StereographicFisheye => {
                let rho = ray_cam.x.hypot(ray_cam.y);
                let theta = rho.atan2(ray_cam.z);
                if theta >= std::f64::consts::PI - 1e-4 {
                    return None;
                }
                let scale = if rho > 1e-12 {
                    (2.0 * self.focal_px * (theta * 0.5).tan()) / (rho * r_norm)
                } else {
                    self.focal_px / r_norm
                };
                (ray_cam.x * scale, ray_cam.y * scale)
            }
        };

        let r2 = xu * xu + yu * yu;
        let r = r2.sqrt();
        // Guard against Brown-Conrady polynomial fold-back outside the physical sensor circle
        let half_w = self.dimensions[0] as f64 * 0.5;
        let half_h = self.dimensions[1] as f64 * 0.5;
        let r_max = half_w.hypot(half_h) / r_norm * 1.18;
        if r > r_max {
            return None;
        }
        let [a, b, c] = self.radial_abc;
        let d = 1.0 - (a + b + c);
        let radial_scale = ((a * r + b) * r + c) * r + d;
        if radial_scale <= 0.1 {
            return None;
        }

        let [p1, p2] = self.tangential_p1p2;
        let xd = xu * radial_scale + (2.0 * p1 * xu * yu + p2 * (r2 + 2.0 * xu * xu));
        let yd = yu * radial_scale + (p1 * (r2 + 2.0 * yu * yu) + 2.0 * p2 * xu * yu);

        let pp = self.principal_point();
        Some(Vector2::new(pp.x + xd * r_norm, pp.y + yd * r_norm))
    }

    /// Inverse projection: Distorted sensor pixel -> unit camera-space bearing ray (+X right, +Y down, +Z forward).
    pub fn unproject_pixel(&self, uv: Vector2<f64>) -> Option<Vector3<f64>> {
        let r_norm = self.half_minor_axis();
        let pp = self.principal_point();
        let xd = (uv.x - pp.x) / r_norm;
        let yd = (uv.y - pp.y) / r_norm;

        let [a, b, c] = self.radial_abc;
        let d = 1.0 - (a + b + c);
        let [p1, p2] = self.tangential_p1p2;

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
            let j = Matrix2::new(
                poly + xu * xu * dpoly_over_r + 2.0 * p1 * yu + 6.0 * p2 * xu,
                xu * yu * dpoly_over_r + 2.0 * p1 * xu + 2.0 * p2 * yu,
                xu * yu * dpoly_over_r + 2.0 * p1 * xu + 2.0 * p2 * yu,
                poly + yu * yu * dpoly_over_r + 6.0 * p1 * yu + 2.0 * p2 * xu,
            );
            let inv = j.try_inverse()?;
            let step = inv * Vector2::new(fx, fy);
            xu -= step.x;
            yu -= step.y;
        }

        let alpha = r_norm / self.focal_px;
        let r = xu.hypot(yu);
        match self.projection {
            LensProjection::Rectilinear => {
                Some(Vector3::new(xu * alpha, yu * alpha, 1.0).normalize())
            }
            LensProjection::EquidistantFisheye => {
                let theta = r * alpha;
                let (sin_t, cos_t) = theta.sin_cos();
                let sinc = if r > 1e-12 { sin_t / r } else { alpha };
                Some(Vector3::new(sinc * xu, sinc * yu, cos_t))
            }
            LensProjection::EquisolidFisheye => {
                let s = (r * alpha * 0.5).clamp(-1.0, 1.0);
                let theta = 2.0 * s.asin();
                let (sin_t, cos_t) = theta.sin_cos();
                let sinc = if r > 1e-12 { sin_t / r } else { alpha };
                Some(Vector3::new(sinc * xu, sinc * yu, cos_t))
            }
            LensProjection::StereographicFisheye => {
                let theta = 2.0 * (r * alpha * 0.5).atan();
                let (sin_t, cos_t) = theta.sin_cos();
                let sinc = if r > 1e-12 { sin_t / r } else { alpha };
                Some(Vector3::new(sinc * xu, sinc * yu, cos_t))
            }
        }
    }
}

/// Extrinsic orientation and radiometric trim for a single merged HDR view.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImagePose {
    /// Camera-to-World SO(3) rotation quaternion.
    pub cam_to_world: UnitQuaternion<f64>,
    /// Residual EV exposure trim solved during photometric alignment.
    pub exposure_ev_offset: f64,
    /// Per-channel white balance trim multipliers in linear ACEScg.
    pub wb_gain_rgb: [f64; 3],
}

impl Default for ImagePose {
    fn default() -> Self {
        Self {
            cam_to_world: UnitQuaternion::identity(),
            exposure_ev_offset: 0.0,
            wb_gain_rgb: [1.0, 1.0, 1.0],
        }
    }
}

impl ImagePose {
    /// Construct from spherical Euler angles in radians (`Ry(yaw) * Rx(pitch) * Rz(roll)`).
    pub fn from_ypr_radians(yaw: f64, pitch: f64, roll: f64) -> Self {
        let rot_y = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), yaw);
        let rot_x = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), pitch);
        let rot_z = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), roll);
        Self {
            cam_to_world: rot_y * rot_x * rot_z,
            exposure_ev_offset: 0.0,
            wb_gain_rgb: [1.0, 1.0, 1.0],
        }
    }

    /// Extracts `(yaw, pitch, roll)` in radians from `cam_to_world = Ry(yaw) * Rx(pitch) * Rz(roll)`.
    pub fn to_ypr_radians(&self) -> (f64, f64, f64) {
        quaternion_to_ypr_radians(&self.cam_to_world)
    }

    /// Returns World-to-Camera 3x3 rotation matrix for inverse warping.
    #[inline]
    pub fn world_to_cam_matrix(&self) -> Matrix3<f64> {
        self.cam_to_world.inverse().to_rotation_matrix().into_inner()
    }
}

/// Extracts standard spherical `(yaw, pitch, roll)` in radians from `cam_to_world = Ry(yaw) * Rx(pitch) * Rz(roll)`.
pub fn quaternion_to_ypr_radians(q: &UnitQuaternion<f64>) -> (f64, f64, f64) {
    let m = q.to_rotation_matrix().into_inner();
    let pitch = (-m[(1, 2)]).clamp(-1.0, 1.0).asin();
    let cos_p = pitch.cos();
    let (yaw, roll) = if cos_p.abs() > 1e-6 {
        (m[(0, 2)].atan2(m[(2, 2)]), m[(1, 0)].atan2(m[(1, 1)]))
    } else {
        ((-m[(2, 0)]).atan2(m[(0, 0)]), 0.0)
    };
    (yaw, pitch, roll)
}

/// Builds a `cam_to_world` quaternion from spherical `(yaw, pitch, roll)` in degrees.
pub fn ypr_degrees_to_quaternion(
    yaw_deg: f64,
    pitch_deg: f64,
    roll_deg: f64,
) -> UnitQuaternion<f64> {
    let qy = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), yaw_deg.to_radians());
    let qp = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), pitch_deg.to_radians());
    let qr = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), roll_deg.to_radians());
    qy * qp * qr
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlPointKind {
    /// Standard 2D-to-2D feature correspondence.
    Normal,
    /// Enforces identical horizon X-alignment (vertical architectural line leveling).
    VerticalLine,
    /// Enforces identical horizon Y-alignment (horizon leveling).
    HorizontalLine,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlPoint {
    pub view_a: ViewId,
    pub view_b: ViewId,
    pub uv_a: [f64; 2],
    pub uv_b: [f64; 2],
    pub weight: f64,
    pub kind: ControlPointKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceBracket {
    pub path: PathBuf,
    pub shutter_seconds: f64,
    pub f_number: f64,
    pub iso: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PanoramaView {
    pub id: ViewId,
    pub lens_id: LensId,
    pub pose: ImagePose,
    pub brackets: Vec<SourceBracket>,
    /// Cached linear 32-bit float tiled HDR scratch asset, if already merged.
    pub merged_cache_path: Option<PathBuf>,
    pub enabled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OutputProjection {
    #[default]
    Equirectangular,
    Cylindrical,
    Rectilinear,
    Mercator,
    Stereographic,
    StereographicDown,
    Fisheye,
}

impl OutputProjection {
    pub const ALL: [OutputProjection; 7] = [
        OutputProjection::Equirectangular,
        OutputProjection::Cylindrical,
        OutputProjection::Rectilinear,
        OutputProjection::Mercator,
        OutputProjection::Stereographic,
        OutputProjection::StereographicDown,
        OutputProjection::Fisheye,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Equirectangular => "Equirectangular",
            Self::Cylindrical => "Cylindrical",
            Self::Rectilinear => "Rectilinear",
            Self::Mercator => "Mercator",
            Self::Stereographic => "Stereographic",
            Self::StereographicDown => "Little Planet",
            Self::Fisheye => "Fisheye",
        }
    }

    pub fn gpu_mode_id(self) -> f32 {
        match self {
            Self::Equirectangular => 0.0,
            Self::Cylindrical => 1.0,
            Self::Rectilinear => 2.0,
            Self::Mercator => 3.0,
            Self::Stereographic => 4.0,
            Self::StereographicDown => 5.0,
            Self::Fisheye => 6.0,
        }
    }

    /// Maps normalized output canvas coordinates `(u_norm, v_norm)` in `[0, 1]^2`
    /// with output FoV `(hfov_rad, vfov_rad)` to a unit world bearing ray.
    /// Returns `None` if outside the valid projection domain.
    pub fn unproject_output_ray(
        self,
        u_norm: f64,
        v_norm: f64,
        hfov_rad: f64,
        vfov_rad: f64,
    ) -> Option<Vector3<f64>> {
        let su = u_norm - 0.5;
        let sv = v_norm - 0.5;
        match self {
            Self::Equirectangular => {
                let lon = su * hfov_rad;
                let lat = sv * vfov_rad;
                let (sin_lat, cos_lat) = lat.sin_cos();
                Some(Vector3::new(cos_lat * lon.sin(), sin_lat, cos_lat * lon.cos()))
            }
            Self::Cylindrical => {
                let lon = su * hfov_rad;
                let half_v = (vfov_rad * 0.5).min(1.48);
                let y = sv * 2.0 * half_v.tan();
                Some(Vector3::new(lon.sin(), y, lon.cos()).normalize())
            }
            Self::Rectilinear => {
                let half_h = (hfov_rad * 0.5).min(1.48);
                let half_v = (vfov_rad * 0.5).min(1.48);
                let x = su * 2.0 * half_h.tan();
                let y = sv * 2.0 * half_v.tan();
                Some(Vector3::new(x, y, 1.0).normalize())
            }
            Self::Mercator => {
                let lon = su * hfov_rad;
                let max_y = (vfov_rad * 0.5).min(1.48).tan().asinh();
                let lat = (sv * 2.0 * max_y).sinh().atan();
                let (sin_lat, cos_lat) = lat.sin_cos();
                Some(Vector3::new(cos_lat * lon.sin(), sin_lat, cos_lat * lon.cos()))
            }
            Self::Stereographic => {
                let max_r = (hfov_rad * 0.25).min(1.48).tan();
                let aspect = vfov_rad / hfov_rad.max(1e-6);
                let x = su * 2.0 * max_r;
                let y = sv * 2.0 * max_r * aspect;
                let r2 = x * x + y * y;
                let denom = 1.0 + r2;
                Some(Vector3::new(2.0 * x / denom, 2.0 * y / denom, (1.0 - r2) / denom).normalize())
            }
            Self::StereographicDown => {
                // Little Planet: stereographic centered on nadir (+Y down)
                let max_r = (hfov_rad * 0.25).min(1.48).tan();
                let aspect = vfov_rad / hfov_rad.max(1e-6);
                let x = su * 2.0 * max_r;
                let z = -sv * 2.0 * max_r * aspect;
                let r2 = x * x + z * z;
                let denom = 1.0 + r2;
                Some(Vector3::new(2.0 * x / denom, (1.0 - r2) / denom, 2.0 * z / denom).normalize())
            }
            Self::Fisheye => {
                // Equidistant circular/full-frame fisheye output
                let max_theta = (hfov_rad * 0.5).min(std::f64::consts::PI);
                let aspect = vfov_rad / hfov_rad.max(1e-6);
                let px = su * 2.0 * max_theta;
                let py = sv * 2.0 * max_theta * aspect;
                let theta = px.hypot(py);
                if theta > std::f64::consts::PI {
                    return None;
                }
                let (sin_t, cos_t) = theta.sin_cos();
                let s = if theta > 1e-12 { sin_t / theta } else { 1.0 };
                Some(Vector3::new(px * s, py * s, cos_t))
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutputSpec {
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub projection: OutputProjection,
    /// Horizontal & vertical FoV in degrees (360.0 x 180.0 for full spherical HDRI).
    pub fov_deg: [f64; 2],
    pub tile_size: u32,
    pub pyramid_levels: u32,
    pub output_path: PathBuf,
}

/// A single non-destructive Clone Stamp dab stored in normalized `[0, 1]` panorama coordinates
/// so it replays identically onto 2K previews and 16K/30K tiled EXR/TIFF exports.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RetouchStroke {
    pub src_uv: [f32; 2],
    pub dst_uv: [f32; 2],
    /// Brush radius as a fraction of panorama width.
    pub radius_u: f32,
    /// Edge hardness in `[0.05, 1.0]`.
    pub hardness: f32,
    /// True for 360° equirectangular panoramas so strokes wrap seamlessly across ±180°.
    #[serde(default)]
    pub wrap_x: bool,
}

/// A non-destructive Guided Gen Fill operation stored with its normalized masks so it
/// can be replayed onto high-resolution exports.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenFillOp {
    pub mask_width: u32,
    pub mask_height: u32,
    pub sample_mask: Vec<u8>,
    pub fill_mask: Vec<u8>,
    #[serde(default)]
    pub wrap_x: bool,
}

/// Non-destructive post-stitch edits (Clone Stamp, Guided Gen Fill, Manual Crop) persisted
/// in `.rustorama` project files and automatically replayed on 16K/30K exports.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PostEditStack {
    #[serde(default)]
    pub retouch_strokes: Vec<RetouchStroke>,
    #[serde(default)]
    pub genfill_ops: Vec<GenFillOp>,
    /// Applied manual crop rectangle `[u0, v0, u1, v1]` in `[0, 1]`.
    #[serde(default)]
    pub manual_crop_uv: Option<[f32; 4]>,
}

/// Root headless-serializable project file (.rustorama, .json, or .toml).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StitchProject {
    pub version: u32,
    pub lenses: BTreeMap<LensId, CameraIntrinsics>,
    pub views: Vec<PanoramaView>,
    pub control_points: Vec<ControlPoint>,
    pub output: OutputSpec,
    #[serde(default)]
    pub post_edits: PostEditStack,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_project_unproject_roundtrip_all_lenses() {
        let projections = [
            LensProjection::Rectilinear,
            LensProjection::EquidistantFisheye,
            LensProjection::EquisolidFisheye,
            LensProjection::StereographicFisheye,
        ];
        for proj in projections {
            let lens = CameraIntrinsics {
                projection: proj,
                dimensions: [4000, 3000],
                focal_px: 2200.0,
                principal_offset_px: [12.5, -7.25],
                radial_abc: [0.008, -0.032, 0.011],
                tangential_p1p2: [0.0004, -0.0003],
                vignetting: [0.0; 3],
            };
            let ray = Vector3::new(0.32, -0.21, 0.92).normalize();
            let uv = lens.project_ray(&ray).expect("projection failed");
            let ray_back = lens.unproject_pixel(uv).expect("unprojection failed");
            assert!(
                (ray - ray_back).norm() < 1e-10,
                "Roundtrip failed for {proj:?}: diff={:e}",
                (ray - ray_back).norm()
            );
        }
    }
}
