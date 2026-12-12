//! VFX HDRI & Backplate Studio Tools (`VFX` workspace mode):
//! - Live 3D IBL Lookdev Spheres (Chrome Mirror, 18% Matte Gray Diffuse, Brushed Metal)
//! - Automatic Solar Peak Analysis & Clipped Sun-Disk Radiance Reconstruction
//! - Virtual Cinema Camera Backplate Extractor (Full Frame, ARRI Alexa 35, RED V-Raptor)
//! - Universal Scene Description (`.usda`) DomeLight & Blender (`.py`) World Rig Export

use anyhow::{Context, Result};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};
use std::path::Path;
use stitch_io::LinearImage;

/// Measured solar & dynamic-range telemetry from a 32-bit scene-linear 360° equirectangular HDRI.
#[derive(Debug, Clone, Copy, Default)]
pub struct SunAnalysis {
    /// Sun azimuth in degrees (`0°` = horizontal center, `-180°..+180°`).
    pub azimuth_deg: f32,
    /// Sun elevation above horizon in degrees (`-90°..+90°`).
    pub elevation_deg: f32,
    /// Peak linear luminance found in the HDRI.
    pub peak_linear: f32,
    /// Peak exposure in stops (`log2(peak_linear)`).
    pub peak_ev: f32,
    /// Median sky/scene linear luminance.
    pub median_linear: f32,
    /// Effective dynamic range in stops (`log2(peak / median)`).
    pub dynamic_range_ev: f32,
    /// Normalized `[u, v]` location of the solar center in `[0, 1]^2`.
    pub sun_uv: [f32; 2],
    /// True if the sun peak appears SDR-clipped (`peak_linear <= 1.25`).
    pub clipped: bool,
}

/// Real-world cinema camera sensor gate presets for Virtual Backplate Extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CinemaSensor {
    FullFrame,
    ArriAlexa35,
    RedVRaptorVV,
}

impl CinemaSensor {
    pub const ALL: [CinemaSensor; 3] = [
        CinemaSensor::FullFrame,
        CinemaSensor::ArriAlexa35,
        CinemaSensor::RedVRaptorVV,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::FullFrame => "Full Frame (36mm)",
            Self::ArriAlexa35 => "ARRI Alexa 35 (28mm)",
            Self::RedVRaptorVV => "RED V-Raptor VV (41mm)",
        }
    }

    /// Horizontal sensor gate width in millimeters.
    pub fn width_mm(self) -> f32 {
        match self {
            Self::FullFrame => 36.0,
            Self::ArriAlexa35 => 27.99,
            Self::RedVRaptorVV => 40.96,
        }
    }
}

/// Analyzes a 32-bit scene-linear equirectangular panorama to locate the solar peak,
/// compute azimuth/elevation, and measure HDR dynamic range.
pub fn analyze_sun_and_hdri(img: &LinearImage) -> SunAnalysis {
    let w = img.width as usize;
    let h = img.height as usize;
    if w == 0 || h == 0 || img.pixels.len() < w * h {
        return SunAnalysis::default();
    }

    let mut peak_luma = 0.0_f32;
    let mut peak_xy = (w / 2, h / 4);
    let mut lumas = Vec::with_capacity((w * h) / 64 + 1);

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let p = img.pixels[row + x];
            if p[3] < 0.5 {
                continue;
            }
            let l = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0);
            if l > peak_luma {
                peak_luma = l;
                peak_xy = (x, y);
            }
            if ((x + y) & 63) == 0 && l > 1e-5 {
                lumas.push(l);
            }
        }
    }

    // Refine sun centroid around the brightest 92% cluster (robust when sun disk is flat-clipped at 1.0)
    let thresh = (peak_luma * 0.92).max(0.5);
    let mut sum_w = 0.0_f64;
    let mut sum_sin = 0.0_f64;
    let mut sum_cos = 0.0_f64;
    let mut sum_v = 0.0_f64;
    let r_search = (w / 24).max(12) as isize;
    let (px0, py0) = (peak_xy.0 as isize, peak_xy.1 as isize);

    for dy in -r_search..=r_search {
        let y = (py0 + dy).clamp(0, h as isize - 1) as usize;
        let row = y * w;
        for dx in -r_search..=r_search {
            let x = (px0 + dx).rem_euclid(w as isize) as usize;
            let p = img.pixels[row + x];
            if p[3] < 0.5 {
                continue;
            }
            let l = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0);
            if l >= thresh {
                let u = (x as f64 + 0.5) / w as f64;
                let v = (y as f64 + 0.5) / h as f64;
                let lon = (u - 0.5) * std::f64::consts::TAU;
                let wt = l as f64;
                sum_sin += lon.sin() * wt;
                sum_cos += lon.cos() * wt;
                sum_v += v * wt;
                sum_w += wt;
            }
        }
    }

    let (sun_u, sun_v) = if sum_w > 0.0 {
        let lon = sum_sin.atan2(sum_cos);
        let u = ((lon / std::f64::consts::TAU) + 0.5).rem_euclid(1.0) as f32;
        let v = (sum_v / sum_w).clamp(0.0, 1.0) as f32;
        (u, v)
    } else {
        (
            (peak_xy.0 as f32 + 0.5) / w as f32,
            (peak_xy.1 as f32 + 0.5) / h as f32,
        )
    };

    let median_linear = if !lumas.is_empty() {
        lumas.sort_by(|a, b| a.total_cmp(b));
        lumas[lumas.len() / 2].max(1e-4)
    } else {
        0.18
    };

    let azimuth_deg = (sun_u - 0.5) * 360.0;
    let elevation_deg = (0.5 - sun_v) * 180.0;
    let peak_ev = peak_luma.max(1e-6).log2();
    let dynamic_range_ev = (peak_luma.max(1e-5) / median_linear).log2().max(0.0);

    SunAnalysis {
        azimuth_deg,
        elevation_deg,
        peak_linear: peak_luma,
        peak_ev,
        median_linear,
        dynamic_range_ev,
        sun_uv: [sun_u, sun_v],
        clipped: peak_luma <= 1.25,
    }
}

/// Reconstructs a physically-plausible unclipped HDR solar peak on a clipped sun disk
/// (warm-white solar core + smooth Gaussian atmospheric corona) so 3D renders cast crisp sunlight shadows.
pub fn reconstruct_clipped_sun(
    img: &mut LinearImage,
    target_peak_linear: f32,
    sun_radius_deg: f32,
) -> SunAnalysis {
    let before = analyze_sun_and_hdri(img);
    let w = img.width as usize;
    let h = img.height as usize;
    if w == 0 || h == 0 || target_peak_linear <= before.peak_linear {
        return before;
    }

    let lon_s = (before.sun_uv[0] - 0.5) * TAU;
    let lat_s = (before.sun_uv[1] - 0.5) * PI;
    let (sl_s, cl_s) = lat_s.sin_cos();
    let sun_dir = [cl_s * lon_s.sin(), sl_s, cl_s * lon_s.cos()];

    let r_core = sun_radius_deg.clamp(0.25, 3.0).to_radians();
    let r_corona = r_core * 3.5;
    let add_peak = (target_peak_linear - before.peak_linear).max(0.0);
    // Slightly warm 5800K solar core tint
    let solar_tint = [1.04_f32, 1.00, 0.92];

    img.pixels
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let v = (y as f32 + 0.5) / h as f32;
            let lat = (v - 0.5) * PI;
            let (sl, cl) = lat.sin_cos();
            for (x, p) in row.iter_mut().enumerate() {
                if p[3] < 0.5 {
                    continue;
                }
                let u = (x as f32 + 0.5) / w as f32;
                let lon = (u - 0.5) * TAU;
                let dx = cl * lon.sin();
                let dy = sl;
                let dz = cl * lon.cos();
                let dot = (dx * sun_dir[0] + dy * sun_dir[1] + dz * sun_dir[2]).clamp(-1.0, 1.0);
                if dot < 0.98 {
                    continue;
                }
                let ang = dot.acos();
                if ang > r_corona * 2.5 {
                    continue;
                }
                let core = (-0.5 * (ang / r_core).powi(2)).exp();
                let corona = 0.08 * (-0.5 * (ang / r_corona).powi(2)).exp();
                let boost = add_peak * (core + corona);
                p[0] += boost * solar_tint[0];
                p[1] += boost * solar_tint[1];
                p[2] += boost * solar_tint[2];
            }
        });

    analyze_sun_and_hdri(img)
}

#[inline]
fn sample_equi_dir(img: &LinearImage, dir: [f32; 3], yaw_offset_rad: f32) -> [f32; 3] {
    let lon = dir[0].atan2(dir[2]) + yaw_offset_rad;
    let lat = dir[1].clamp(-1.0, 1.0).asin();
    let u = ((lon / TAU) + 0.5).rem_euclid(1.0);
    let v = ((lat / PI) + 0.5).clamp(0.0, 0.9999);
    let x = ((u * img.width as f32) as u32).min(img.width.saturating_sub(1));
    let y = ((v * img.height as f32) as u32).min(img.height.saturating_sub(1));
    let p = img.pixel(x, y);
    if p[3] > 0.5 {
        [p[0], p[1], p[2]]
    } else {
        [0.02, 0.02, 0.025]
    }
}

/// Renders a live VFX Lookdev Preview containing 3 physically-based spheres lit directly
/// by the 32-bit scene-linear stitched HDRI:
/// - **Left:** Chrome Mirror Sphere (100% specular reflection — inspect seams, horizon, sun)
/// - **Center:** 18% Matte Gray Diffuse Sphere (cosine-weighted hemispherical IBL + direct sun peak — inspect shadow contrast & light color!)
/// - **Right:** Brushed Metal Sphere (roughness 0.25 GGX lobe — inspect highlight roll-off & sun energy)
pub fn render_lookdev_spheres(
    hdri: &LinearImage,
    yaw_offset_rad: f32,
    out_w: u32,
    out_h: u32,
) -> LinearImage {
    let ow = out_w.clamp(360, 1200) as usize;
    let oh = out_h.clamp(160, 520) as usize;
    let mut out = LinearImage::new(ow as u32, oh as u32);
    if hdri.width == 0 || hdri.height == 0 {
        return out;
    }

    // Build a compact 64x32 irradiance environment map + brightest solar directional peak
    // so diffuse & rough-metal IBL evaluate smoothly at interactive 60 FPS!
    let (ew, eh) = (64usize, 32usize);
    let mut env_dirs = Vec::with_capacity(ew * eh);
    let mut env_rad = Vec::with_capacity(ew * eh);
    let mut sun_rad = [0.0_f32; 3];
    let mut sun_dir = [0.0_f32, -1.0, 0.0];
    let mut max_luma = 0.0_f32;

    for ey in 0..eh {
        let v = (ey as f32 + 0.5) / eh as f32;
        let lat = (v - 0.5) * PI;
        let (sl, cl) = lat.sin_cos();
        let solid_w = cl.max(0.05) * (TAU / ew as f32) * (PI / eh as f32);
        for ex in 0..ew {
            let u = (ex as f32 + 0.5) / ew as f32;
            let lon = (u - 0.5) * TAU;
            let d = [cl * lon.sin(), sl, cl * lon.cos()];
            let c = sample_equi_dir(hdri, d, yaw_offset_rad);
            let l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            if l > max_luma {
                max_luma = l;
                sun_rad = c;
                sun_dir = d;
            }
            env_dirs.push(d);
            env_rad.push([c[0] * solid_w, c[1] * solid_w, c[2] * solid_w]);
        }
    }

    // Also include high-resolution peak sun contribution if the coarse 64x32 grid missed a narrow sun disk
    let sun_info = analyze_sun_and_hdri(hdri);
    if sun_info.peak_linear > max_luma * 1.25 {
        let lon_s = (sun_info.sun_uv[0] - 0.5) * TAU - yaw_offset_rad;
        let lat_s = (sun_info.sun_uv[1] - 0.5) * PI;
        let (sl, cl) = lat_s.sin_cos();
        sun_dir = [cl * lon_s.sin(), sl, cl * lon_s.cos()];
        let sx = ((sun_info.sun_uv[0] * hdri.width as f32) as u32).min(hdri.width - 1);
        let sy = ((sun_info.sun_uv[1] * hdri.height as f32) as u32).min(hdri.height - 1);
        let sp = hdri.pixel(sx, sy);
        sun_rad = [sp[0], sp[1], sp[2]];
    }
    let sun_solid_angle = 0.0018_f32; // ~1.4° effective solar disk solid angle

    let centers_x = [ow as f32 * 0.20, ow as f32 * 0.50, ow as f32 * 0.80];
    let cy = oh as f32 * 0.50;
    let radius = (oh as f32 * 0.39).min(ow as f32 * 0.135);

    out.pixels
        .par_chunks_exact_mut(ow)
        .enumerate()
        .for_each(|(py, row)| {
            let fy = py as f32 + 0.5;
            for (px, dst) in row.iter_mut().enumerate() {
                let fx = px as f32 + 0.5;

                // Subtle studio background sampled softly from HDRI horizon
                let bg_lon = ((fx / ow as f32) - 0.5) * 1.4;
                let bg_lat = ((fy / oh as f32) - 0.5) * 0.7;
                let (bsl, bcl) = bg_lat.sin_cos();
                let bg = sample_equi_dir(hdri, [bcl * bg_lon.sin(), bsl, bcl * bg_lon.cos()], yaw_offset_rad);
                let mut col = [bg[0] * 0.18, bg[1] * 0.18, bg[2] * 0.18];

                for (si, &cx) in centers_x.iter().enumerate() {
                    let nx = (fx - cx) / radius;
                    let ny = (fy - cy) / radius;
                    let r2 = nx * nx + ny * ny;
                    if r2 > 1.0 {
                        continue;
                    }
                    // Camera looks along +Z; sphere front faces -Z
                    let nz = -(1.0 - r2).sqrt();
                    let n = [nx, ny, nz];
                    let v_dir = [0.0_f32, 0.0, -1.0]; // vector from surface to camera

                    if si == 0 {
                        // Sphere 0: Chrome Mirror (100% specular reflection)
                        let ndv = n[0] * v_dir[0] + n[1] * v_dir[1] + n[2] * v_dir[2];
                        let refl = [
                            2.0 * ndv * n[0] - v_dir[0],
                            2.0 * ndv * n[1] - v_dir[1],
                            2.0 * ndv * n[2] - v_dir[2],
                        ];
                        let r_col = sample_equi_dir(hdri, refl, yaw_offset_rad);
                        col = [r_col[0] * 0.94, r_col[1] * 0.94, r_col[2] * 0.94];
                    } else if si == 1 {
                        // Sphere 1: 18% Matte Gray Diffuse Ball (true hemispherical irradiance + sun peak)
                        let mut irr = [0.0_f32; 3];
                        for (ed, er) in env_dirs.iter().zip(&env_rad) {
                            let ndl = (n[0] * ed[0] + n[1] * ed[1] + n[2] * ed[2]).max(0.0);
                            if ndl > 0.0 {
                                irr[0] += er[0] * ndl;
                                irr[1] += er[1] * ndl;
                                irr[2] += er[2] * ndl;
                            }
                        }
                        let ndl_sun = (n[0] * sun_dir[0] + n[1] * sun_dir[1] + n[2] * sun_dir[2]).max(0.0);
                        irr[0] += sun_rad[0] * sun_solid_angle * ndl_sun;
                        irr[1] += sun_rad[1] * sun_solid_angle * ndl_sun;
                        irr[2] += sun_rad[2] * sun_solid_angle * ndl_sun;
                        let albedo_over_pi = 0.18 / PI;
                        col = [
                            irr[0] * albedo_over_pi,
                            irr[1] * albedo_over_pi,
                            irr[2] * albedo_over_pi,
                        ];
                    } else {
                        // Sphere 2: Brushed Metal (roughness = 0.25 glossy specular lobe)
                        let ndv = (n[0] * v_dir[0] + n[1] * v_dir[1] + n[2] * v_dir[2]).max(0.001);
                        let refl = [
                            2.0 * ndv * n[0] - v_dir[0],
                            2.0 * ndv * n[1] - v_dir[1],
                            2.0 * ndv * n[2] - v_dir[2],
                        ];
                        let mut spec = [0.0_f32; 3];
                        let mut w_sum = 0.0_f32;
                        for (ed, er) in env_dirs.iter().zip(&env_rad) {
                            let rdl = (refl[0] * ed[0] + refl[1] * ed[1] + refl[2] * ed[2]).max(0.0);
                            if rdl > 0.2 {
                                let lobe = rdl.powi(18);
                                spec[0] += er[0] * lobe;
                                spec[1] += er[1] * lobe;
                                spec[2] += er[2] * lobe;
                                w_sum += lobe;
                            }
                        }
                        let norm = 1.0 / w_sum.max(0.05);
                        let rdl_sun = (refl[0] * sun_dir[0] + refl[1] * sun_dir[1] + refl[2] * sun_dir[2]).max(0.0);
                        let sun_lobe = rdl_sun.powi(24) * 0.015;
                        // Warm titanium/aluminum metallic F0
                        let f0 = [0.88_f32, 0.85, 0.80];
                        col = [
                            (spec[0] * norm * 6.0 + sun_rad[0] * sun_lobe) * f0[0],
                            (spec[1] * norm * 6.0 + sun_rad[1] * sun_lobe) * f0[1],
                            (spec[2] * norm * 6.0 + sun_rad[2] * sun_lobe) * f0[2],
                        ];
                    }
                    break;
                }

                *dst = [col[0], col[1], col[2], 1.0];
            }
        });

    out
}

/// Extracts a distortion-free rectilinear VFX cinema backplate from a 360° equirectangular panorama
/// using real-world cinema sensor gate width and focal length (mm).
pub fn extract_cinema_backplate(
    equi: &LinearImage,
    yaw_deg: f32,
    pitch_deg: f32,
    sensor: CinemaSensor,
    focal_mm: f32,
    aspect: f32,
    out_w: u32,
) -> LinearImage {
    let ow = out_w.clamp(256, 8192);
    let oh = ((ow as f32 / aspect.clamp(1.0, 3.0)).round() as u32).clamp(128, 4320);
    let mut out = LinearImage::new(ow, oh);
    if equi.width == 0 || equi.height == 0 {
        return out;
    }

    let half_tan_h = (sensor.width_mm() * 0.5) / focal_mm.clamp(10.0, 200.0);
    let half_tan_v = half_tan_h / aspect.clamp(1.0, 3.0);

    let yaw = yaw_deg.to_radians();
    let pitch = pitch_deg.to_radians();
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();

    // Camera basis in world frame (Y down, Z forward)
    let fwd = [cp * sy, sp, cp * cy];
    let right = [cy, 0.0, -sy];
    let down = [-sp * sy, cp, -sp * cy];

    let ew = equi.width as f32;
    let eh = equi.height as f32;

    out.pixels
        .par_chunks_exact_mut(ow as usize)
        .enumerate()
        .for_each(|(py, row)| {
            let ny = (((py as f32 + 0.5) / oh as f32) * 2.0 - 1.0) * half_tan_v;
            for (px, dst) in row.iter_mut().enumerate() {
                let nx = (((px as f32 + 0.5) / ow as f32) * 2.0 - 1.0) * half_tan_h;
                let rx = fwd[0] + nx * right[0] + ny * down[0];
                let ry = fwd[1] + nx * right[1] + ny * down[1];
                let rz = fwd[2] + nx * right[2] + ny * down[2];
                let inv_len = 1.0 / (rx * rx + ry * ry + rz * rz).sqrt().max(1e-8);
                let dx = rx * inv_len;
                let dy = ry * inv_len;
                let dz = rz * inv_len;

                let lon = dx.atan2(dz);
                let lat = dy.clamp(-1.0, 1.0).asin();
                let u = ((lon / TAU) + 0.5).rem_euclid(1.0);
                let v = ((lat / PI) + 0.5).clamp(0.0, 0.9999);
                let fx = (u * ew).rem_euclid(ew);
                let fy = (v * eh).clamp(0.0, eh - 1.001);
                *dst = crate::sample_bilinear_wrap_x(equi, fx, fy);
            }
        });

    out
}

/// Exports a ready-to-import Universal Scene Description (`.usda`) DomeLight + matched DistantLight sun rig.
pub fn write_usd_domelight_rig(path: &Path, hdri_filename: &str, sun: &SunAnalysis) -> Result<()> {
    let usda = format!(
        r#"#usda 1.0
(
    doc = "Exported by Rust'o'rama VFX Studio"
    upAxis = "Y"
    metersPerUnit = 1.0
)

def Xform "RustORama_HDRI_Rig"
{{
    def DomeLight "SkyDome"
    {{
        asset inputs:texture:file = @./{hdri_filename}@
        token inputs:texture:format = "latlong"
        float inputs:intensity = 1.0
        float inputs:exposure = 0.0
    }}

    def DistantLight "MatchedSun"
    {{
        float inputs:intensity = {sun_int:.2}
        float inputs:angle = 0.53
        color3f inputs:color = (1.0, 0.97, 0.92)
        double3 xformOp:rotateXYZ = ({elev:.3}, {azim:.3}, 0.0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
}}
"#,
        hdri_filename = hdri_filename,
        sun_int = (sun.peak_linear * 0.015).clamp(1.0, 50.0),
        elev = -sun.elevation_deg,
        azim = -sun.azimuth_deg,
    );
    std::fs::write(path, usda)
        .with_context(|| format!("Failed to write USD DomeLight rig {}", path.display()))
}

/// Exports a ready-to-run Blender Python (`.py`) script that configures the World HDRI environment
/// and creates a matched directional Sun lamp aligned to the stitched HDRI's solar azimuth & elevation.
pub fn write_blender_world_script(
    path: &Path,
    hdri_filename: &str,
    sun: &SunAnalysis,
) -> Result<()> {
    let py = format!(
        r#"# Exported by Rust'o'rama VFX Studio — Run inside Blender's Scripting workspace
import bpy, math, os

hdri_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), r"{hdri_filename}")

world = bpy.context.scene.world or bpy.data.worlds.new("RustORama_World")
bpy.context.scene.world = world
world.use_nodes = True
nt = world.node_tree
nt.nodes.clear()

out_node = nt.nodes.new("ShaderNodeOutputWorld")
bg_node = nt.nodes.new("ShaderNodeBackground")
env_node = nt.nodes.new("ShaderNodeTexEnvironment")
if os.path.exists(hdri_path):
    env_node.image = bpy.data.images.load(hdri_path)

nt.links.new(env_node.outputs["Color"], bg_node.inputs["Color"])
nt.links.new(bg_node.outputs["Background"], out_node.inputs["Surface"])

# Create matched directional Sun lamp (Azimuth={azim:.2} deg, Elevation={elev:.2} deg)
sun_data = bpy.data.lights.new(name="RustORama_Sun", type="SUN")
sun_data.energy = {sun_energy:.2}
sun_data.angle = math.radians(0.53)
sun_obj = bpy.data.objects.new(name="RustORama_Sun", object_data=sun_data)
bpy.context.collection.objects.link(sun_obj)
sun_obj.rotation_euler = (math.radians(90.0 - {elev:.3}), 0.0, math.radians({azim:.3}))
print("Loaded Rust'o'rama HDRI & Sun Rig:", hdri_path)
"#,
        hdri_filename = hdri_filename,
        azim = sun.azimuth_deg,
        elev = sun.elevation_deg,
        sun_energy = (sun.peak_linear * 0.05).clamp(1.0, 25.0),
    );
    std::fs::write(path, py)
        .with_context(|| format!("Failed to write Blender rig script {}", path.display()))
}

/// Standard 24-patch Macbeth ColorChecker D65 Linear sRGB reference values (6 columns × 4 rows).
const MACBETH_REF_LINEAR: [[f32; 3]; 24] = [
    // Row 1: Dark Skin, Light Skin, Blue Sky, Foliage, Blue Flower, Bluish Green
    [0.168, 0.082, 0.056], [0.565, 0.319, 0.223], [0.114, 0.202, 0.347],
    [0.102, 0.147, 0.056], [0.223, 0.216, 0.440], [0.133, 0.515, 0.413],
    // Row 2: Orange, Purplish Blue, Moderate Red, Purple, Yellow Green, Orange Yellow
    [0.694, 0.205, 0.028], [0.070, 0.105, 0.392], [0.546, 0.095, 0.122],
    [0.107, 0.044, 0.144], [0.352, 0.503, 0.051], [0.768, 0.366, 0.025],
    // Row 3: Blue, Green, Red, Yellow, Magenta, Cyan
    [0.028, 0.050, 0.314], [0.067, 0.305, 0.070], [0.434, 0.036, 0.044],
    [0.847, 0.584, 0.015], [0.515, 0.091, 0.305], [0.000, 0.235, 0.392],
    // Row 4: White, Neutral 8, Neutral 6.5, Neutral 5, Neutral 3.5, Black
    [0.913, 0.913, 0.896], [0.591, 0.591, 0.591], [0.362, 0.362, 0.362],
    [0.198, 0.198, 0.198], [0.090, 0.090, 0.090], [0.031, 0.031, 0.031],
];

/// Result of a 24-patch Macbeth ColorChecker linear 3×3 color matrix calibration.
#[derive(Debug, Clone, Copy)]
pub struct MacbethCalibration {
    /// Row-major 3×3 linear RGB color correction matrix.
    pub matrix: [[f32; 3]; 3],
    /// RMS linear color error across the 24 patches before calibration.
    pub rms_before: f32,
    /// RMS linear color error across the 24 patches after calibration.
    pub rms_after: f32,
}

/// Samples a 6×4 Macbeth ColorChecker chart inside `chart_rect_uv` (`[u0, v0, u1, v1]`)
/// of a 32-bit linear reference image and solves the least-squares 3×3 linear Color
/// Correction Matrix (`CCM`) against D65 reference patches.
pub fn calibrate_macbeth_colorchecker(
    chart_img: &LinearImage,
    chart_rect_uv: [f32; 4],
) -> MacbethCalibration {
    let w = chart_img.width as f32;
    let h = chart_img.height as f32;
    let [u0, v0, u1, v1] = chart_rect_uv;
    let mut measured = [[0.0_f32; 3]; 24];

    for row in 0..4 {
        for col in 0..6 {
            let cu = u0 + ((col as f32 + 0.5) / 6.0) * (u1 - u0);
            let cv = v0 + ((row as f32 + 0.5) / 4.0) * (v1 - v0);
            let cx = (cu * w) as i32;
            let cy = (cv * h) as i32;
            let rad = (((u1 - u0) * w / 28.0).round() as i32).clamp(2, 16);
            let mut sum = [0.0_f32; 3];
            let mut cnt = 0.0_f32;
            for dy in -rad..=rad {
                let py = (cy + dy).clamp(0, chart_img.height as i32 - 1) as u32;
                for dx in -rad..=rad {
                    let px = (cx + dx).clamp(0, chart_img.width as i32 - 1) as u32;
                    let p = chart_img.pixel(px, py);
                    if p[3] > 0.5 {
                        sum[0] += p[0].max(0.0);
                        sum[1] += p[1].max(0.0);
                        sum[2] += p[2].max(0.0);
                        cnt += 1.0;
                    }
                }
            }
            let idx = row * 6 + col;
            if cnt > 0.0 {
                measured[idx] = [sum[0] / cnt, sum[1] / cnt, sum[2] / cnt];
            }
        }
    }

    // Solve 3x3 CCM M minimizing || M * measured_i - ref_i ||^2 via Ridge-stabilized normal equations
    let mut ata = nalgebra::Matrix3::<f64>::from_diagonal_element(1e-4);
    let mut atb = nalgebra::Matrix3::<f64>::zeros();
    for i in 0..24 {
        let m = nalgebra::Vector3::new(
            measured[i][0] as f64,
            measured[i][1] as f64,
            measured[i][2] as f64,
        );
        let r = nalgebra::Vector3::new(
            MACBETH_REF_LINEAR[i][0] as f64,
            MACBETH_REF_LINEAR[i][1] as f64,
            MACBETH_REF_LINEAR[i][2] as f64,
        );
        ata += m * m.transpose();
        atb += m * r.transpose();
    }

    let ccm_t = ata
        .try_inverse()
        .map(|inv| inv * atb)
        .unwrap_or_else(nalgebra::Matrix3::identity);
    let ccm = ccm_t.transpose();

    let matrix = [
        [ccm[(0, 0)] as f32, ccm[(0, 1)] as f32, ccm[(0, 2)] as f32],
        [ccm[(1, 0)] as f32, ccm[(1, 1)] as f32, ccm[(1, 2)] as f32],
        [ccm[(2, 0)] as f32, ccm[(2, 1)] as f32, ccm[(2, 2)] as f32],
    ];

    let mut sq_before = 0.0_f32;
    let mut sq_after = 0.0_f32;
    for i in 0..24 {
        let m = measured[i];
        let r = MACBETH_REF_LINEAR[i];
        for c in 0..3 {
            let db = m[c] - r[c];
            sq_before += db * db;
            let cal = matrix[c][0] * m[0] + matrix[c][1] * m[1] + matrix[c][2] * m[2];
            let da = cal - r[c];
            sq_after += da * da;
        }
    }

    MacbethCalibration {
        matrix,
        rms_before: (sq_before / 72.0).sqrt(),
        rms_after: (sq_after / 72.0).sqrt(),
    }
}

/// Applies a 3×3 linear color correction matrix (e.g. from Macbeth ColorChecker calibration)
/// across a 32-bit scene-linear HDRI in parallel.
pub fn apply_color_matrix_3x3(img: &mut LinearImage, m: [[f32; 3]; 3]) {
    img.pixels.par_iter_mut().for_each(|p| {
        if p[3] < 0.5 {
            return;
        }
        let r = p[0];
        let g = p[1];
        let b = p[2];
        p[0] = (m[0][0] * r + m[0][1] * g + m[0][2] * b).max(0.0);
        p[1] = (m[1][0] * r + m[1][1] * g + m[1][2] * b).max(0.0);
        p[2] = (m[2][0] * r + m[2][1] * g + m[2][2] * b).max(0.0);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_macbeth_colorchecker_recovers_color_cast() {
        // Synthesize a 24-patch Macbeth chart with a strong green/blue tint + 0.5x exposure cast
        let mut chart = LinearImage::new(240, 160);
        for row in 0..4 {
            for col in 0..6 {
                let ref_c = MACBETH_REF_LINEAR[row * 6 + col];
                // Cast: R*0.65, G*1.15, B*0.85
                let cast = [ref_c[0] * 0.65, ref_c[1] * 1.15, ref_c[2] * 0.85, 1.0];
                for y in (row * 40)..((row + 1) * 40) {
                    for x in (col * 40)..((col + 1) * 40) {
                        chart.set_pixel(x as u32, y as u32, cast);
                    }
                }
            }
        }
        let cal = calibrate_macbeth_colorchecker(&chart, [0.0, 0.0, 1.0, 1.0]);
        assert!(
            cal.rms_after < cal.rms_before * 0.1 && cal.rms_after < 0.01,
            "Expected Macbeth CCM to eliminate color cast: before={}, after={}",
            cal.rms_before,
            cal.rms_after
        );
    }

    #[test]
    fn test_sun_analysis_and_clipped_sun_reconstruction() {
        let mut img = LinearImage::new(256, 128);
        for y in 0..128 {
            for x in 0..256 {
                // Clipped sky + flat 1.0 sun disk centered at (128, 32) -> az=0 deg, el=+45 deg
                let d2 = ((x as f32 - 128.0).powi(2) + (y as f32 - 32.0).powi(2)).sqrt();
                let c = if d2 < 4.0 {
                    [1.0, 1.0, 1.0, 1.0]
                } else {
                    [0.12, 0.22, 0.45, 1.0]
                };
                img.set_pixel(x, y, c);
            }
        }
        let before = analyze_sun_and_hdri(&img);
        assert!(before.clipped, "Expected clipped sun detection");
        assert!(before.azimuth_deg.abs() < 5.0, "az={}", before.azimuth_deg);
        assert!((before.elevation_deg - 45.0).abs() < 5.0, "el={}", before.elevation_deg);

        let after = reconstruct_clipped_sun(&mut img, 2000.0, 0.8);
        assert!(!after.clipped, "Reconstructed sun should be unclipped HDR");
        assert!(after.peak_linear > 1500.0, "peak={}", after.peak_linear);
    }

    #[test]
    fn test_lookdev_spheres_and_cinema_backplate() {
        let mut hdri = LinearImage::new(128, 64);
        for p in &mut hdri.pixels {
            *p = [0.25, 0.45, 0.85, 1.0];
        }
        let spheres = render_lookdev_spheres(&hdri, 0.0, 480, 200);
        assert_eq!((spheres.width, spheres.height), (480, 200));
        // Center of 18% matte gray ball (240, 100) must be lit (> 0.01 linear)
        let matte = spheres.pixel(240, 100);
        assert!(matte[2] > 0.01 && matte[2].is_finite(), "matte={matte:?}");

        let plate = extract_cinema_backplate(
            &hdri,
            0.0,
            0.0,
            CinemaSensor::ArriAlexa35,
            35.0,
            2.39,
            640,
        );
        assert_eq!(plate.width, 640);
        assert!((plate.height as f32 - 268.0).abs() <= 2.0);
    }
}
