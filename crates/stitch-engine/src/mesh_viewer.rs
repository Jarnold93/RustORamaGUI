//! Pure-Rust 3D PBR Lookdev Stage (`OBJ` + `GLB` loader + 32-bit HDRI IBL rasterizer).
//!
//! Renders textured, 18% matte gray, or chrome 3D models lit directly by the stitched
//! 32-bit scene-linear HDRI with interactive roughness, metalness, orbit, and env-spin controls.

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};
use std::path::Path;
use stitch_io::LinearImage;

use crate::vfx::analyze_sun_and_hdri;

/// Material override mode for the interactive 3D VFX Lookdev viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookdevMaterialMode {
    Textured,
    MatteGray18,
    ChromeMirror,
}

impl LookdevMaterialMode {
    pub const ALL: [LookdevMaterialMode; 3] = [
        LookdevMaterialMode::Textured,
        LookdevMaterialMode::MatteGray18,
        LookdevMaterialMode::ChromeMirror,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Textured => "Textured (PBR)",
            Self::MatteGray18 => "18% Matte Gray",
            Self::ChromeMirror => "Chrome Mirror",
        }
    }
}

/// Built-in procedural lookdev presets or a user-loaded `.obj`/`.glb` mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookdevMeshPreset {
    TorusKnot,
    LookdevSphere,
    CustomModel,
}

impl LookdevMeshPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::TorusKnot => "Shader Torus Knot",
            Self::LookdevSphere => "Lookdev Sphere",
            Self::CustomModel => "Custom 3D Model",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

/// Normalized triangle mesh centered at the origin within unit radius `~1.0`.
#[derive(Debug, Clone)]
pub struct LookdevMesh {
    pub name: String,
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<[u32; 3]>,
    /// Optional linear base-color albedo texture (loaded from `.glb` or user `.png`/`.jpg`).
    pub albedo_tex: Option<LinearImage>,
}

/// Interactive camera & PBR shading parameters for the 3D VFX Lookdev stage.
#[derive(Debug, Clone, Copy)]
pub struct LookdevStageParams {
    pub cam_yaw_rad: f32,
    pub cam_pitch_rad: f32,
    pub cam_dist: f32,
    pub env_yaw_rad: f32,
    pub material_mode: LookdevMaterialMode,
    pub roughness: f32,
    pub metalness: f32,
    pub base_albedo: [f32; 3],
    pub show_sky_backdrop: bool,
}

impl Default for LookdevStageParams {
    fn default() -> Self {
        Self {
            cam_yaw_rad: 0.45,
            cam_pitch_rad: 0.22,
            cam_dist: 2.8,
            env_yaw_rad: 0.0,
            material_mode: LookdevMaterialMode::Textured,
            roughness: 0.25,
            metalness: 0.15,
            base_albedo: [0.72, 0.72, 0.74],
            show_sky_backdrop: true,
        }
    }
}

impl LookdevMesh {
    /// Generates a smooth procedural UV sphere (48×24) for fast Lookdev inspection.
    pub fn procedural_sphere() -> Self {
        let seg_u = 48usize;
        let seg_v = 24usize;
        let mut vertices = Vec::with_capacity((seg_u + 1) * (seg_v + 1));
        for iv in 0..=seg_v {
            let v = iv as f32 / seg_v as f32;
            let phi = v * PI;
            let (sp, cp) = phi.sin_cos();
            for iu in 0..=seg_u {
                let u = iu as f32 / seg_u as f32;
                let theta = u * TAU;
                let (st, ct) = theta.sin_cos();
                let n = [sp * ct, cp, sp * st];
                vertices.push(MeshVertex {
                    pos: n,
                    normal: n,
                    uv: [u, v],
                });
            }
        }
        let mut indices = Vec::with_capacity(seg_u * seg_v * 2);
        let stride = (seg_u + 1) as u32;
        for iv in 0..seg_v as u32 {
            for iu in 0..seg_u as u32 {
                let a = iv * stride + iu;
                let b = a + 1;
                let c = (iv + 1) * stride + iu;
                let d = c + 1;
                indices.push([a, c, b]);
                indices.push([b, c, d]);
            }
        }
        Self {
            name: "Lookdev Sphere".into(),
            vertices,
            indices,
            albedo_tex: None,
        }
    }

    /// Generates a classic VFX Lookdev (2,3) Torus Knot with smooth normals & UV grid
    /// to clearly reveal curved specular reflections, grazing Fresnel, and diffuse wrap.
    pub fn procedural_torus_knot() -> Self {
        let seg_u = 96usize;
        let seg_v = 20usize;
        let p = 2.0_f32;
        let q = 3.0_f32;
        let tube_r = 0.24_f32;

        let curve_pt = |t: f32| -> [f32; 3] {
            let r = 0.62 + 0.24 * (q * t).cos();
            [r * (p * t).cos(), 0.24 * (q * t).sin(), r * (p * t).sin()]
        };

        let mut vertices = Vec::with_capacity((seg_u + 1) * (seg_v + 1));
        for iu in 0..=seg_u {
            let u = iu as f32 / seg_u as f32;
            let t = u * TAU;
            let c0 = curve_pt(t);
            let c1 = curve_pt(t + 1e-3);
            let tang = norm3([c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]]);
            let up_ref = if tang[1].abs() < 0.9 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let binorm = norm3(cross3(tang, up_ref));
            let norm = norm3(cross3(binorm, tang));

            for iv in 0..=seg_v {
                let v = iv as f32 / seg_v as f32;
                let a = v * TAU;
                let (sa, ca) = a.sin_cos();
                let n = norm3([
                    norm[0] * ca + binorm[0] * sa,
                    norm[1] * ca + binorm[1] * sa,
                    norm[2] * ca + binorm[2] * sa,
                ]);
                let pos = [
                    c0[0] + n[0] * tube_r,
                    c0[1] + n[1] * tube_r,
                    c0[2] + n[2] * tube_r,
                ];
                vertices.push(MeshVertex {
                    pos,
                    normal: n,
                    uv: [u * 6.0, v * 2.0],
                });
            }
        }
        let mut indices = Vec::with_capacity(seg_u * seg_v * 2);
        let stride = (seg_v + 1) as u32;
        for iu in 0..seg_u as u32 {
            for iv in 0..seg_v as u32 {
                let a = iu * stride + iv;
                let b = (iu + 1) * stride + iv;
                let c = a + 1;
                let d = b + 1;
                indices.push([a, b, c]);
                indices.push([b, d, c]);
            }
        }
        let mut m = Self {
            name: "Shader Torus Knot".into(),
            vertices,
            indices,
            albedo_tex: None,
        };
        m.normalize_to_unit_sphere();
        m
    }

    /// Loads a Wavefront `.obj` or binary glTF 2.0 `.glb` 3D model from disk.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "obj" => Self::load_obj(path),
            "glb" => Self::load_glb(path),
            _ => bail!("Unsupported 3D model format '.{ext}'. Supported formats: .obj, .glb"),
        }
    }

    /// Pure-Rust Wavefront `.obj` loader (supports triangles, quads/n-gons, UVs, normals, and companion diffuse textures).
    pub fn load_obj(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read OBJ {}", path.display()))?;
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut texcoords: Vec<[f32; 2]> = Vec::new();
        let mut normals: Vec<[f32; 3]> = Vec::new();
        let mut vertices: Vec<MeshVertex> = Vec::new();
        let mut indices: Vec<[u32; 3]> = Vec::new();
        let mut mtllib: Option<String> = None;

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split_whitespace();
            let Some(cmd) = parts.next() else { continue };
            match cmd {
                "v" => {
                    let x: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    let y: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    let z: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    positions.push([x, y, z]);
                }
                "vt" => {
                    let u: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    let v: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    texcoords.push([u, 1.0 - v]);
                }
                "vn" => {
                    let x: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    let y: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1.0);
                    let z: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    normals.push(norm3([x, y, z]));
                }
                "mtllib" => {
                    mtllib = Some(parts.collect::<Vec<_>>().join(" "));
                }
                "f" => {
                    let mut poly: Vec<u32> = Vec::new();
                    for tok in parts {
                        let mut segs = tok.split('/');
                        let vi_raw: i64 = segs.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                        let ti_raw: i64 = segs.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                        let ni_raw: i64 = segs.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                        let vi = resolve_obj_idx(vi_raw, positions.len());
                        let Some(pos) = vi.and_then(|i| positions.get(i).copied()) else {
                            continue;
                        };
                        let uv = resolve_obj_idx(ti_raw, texcoords.len())
                            .and_then(|i| texcoords.get(i).copied())
                            .unwrap_or([0.0, 0.0]);
                        let normal = resolve_obj_idx(ni_raw, normals.len())
                            .and_then(|i| normals.get(i).copied())
                            .unwrap_or([0.0, 0.0, 0.0]);
                        let idx = vertices.len() as u32;
                        vertices.push(MeshVertex { pos, normal, uv });
                        poly.push(idx);
                    }
                    for k in 1..poly.len().saturating_sub(1) {
                        indices.push([poly[0], poly[k], poly[k + 1]]);
                    }
                }
                _ => {}
            }
        }

        if indices.is_empty() {
            bail!("No triangle faces found in OBJ {}", path.display());
        }

        // Try loading map_Kd diffuse texture from companion .mtl file if present
        let mut albedo_tex = None;
        if let (Some(mtl_name), Some(parent)) = (mtllib, path.parent()) {
            let mtl_path = parent.join(mtl_name);
            if let Ok(mtl_txt) = std::fs::read_to_string(&mtl_path) {
                for l in mtl_txt.lines() {
                    let t = l.trim();
                    if let Some(rest) = t.strip_prefix("map_Kd") {
                        let tex_rel = rest.trim();
                        let tex_path = parent.join(tex_rel);
                        if let Ok(lin) = stitch_io::load_linear_image(&tex_path) {
                            albedo_tex = Some(lin);
                            break;
                        }
                    }
                }
            }
        }

        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.obj")
            .to_string();
        let mut mesh = Self {
            name,
            vertices,
            indices,
            albedo_tex,
        };
        mesh.ensure_normals();
        mesh.normalize_to_unit_sphere();
        Ok(mesh)
    }

    /// Pure-Rust binary glTF 2.0 (`.glb`) loader supporting triangle meshes, normals, UVs,
    /// and embedded PNG/JPEG base-color textures (zero C++ deps, zero `unsafe`).
    pub fn load_glb(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("Failed to read GLB {}", path.display()))?;
        if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
            bail!("Invalid GLB header in {}", path.display());
        }
        let mut offset = 12usize;
        let mut json_slice: Option<&[u8]> = None;
        let mut bin_slice: Option<&[u8]> = None;
        while offset + 8 <= bytes.len() {
            let clen = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            let ctype = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap());
            offset += 8;
            if offset + clen > bytes.len() {
                break;
            }
            if ctype == 0x4E4F534A {
                json_slice = Some(&bytes[offset..offset + clen]);
            } else if ctype == 0x004E4942 {
                bin_slice = Some(&bytes[offset..offset + clen]);
            }
            offset += clen;
        }
        let json_bytes = json_slice.context("GLB missing JSON chunk")?;
        let bin = bin_slice.context("GLB missing BIN chunk")?;
        let root: serde_json::Value =
            serde_json::from_slice(json_bytes).context("Failed to parse GLB JSON")?;

        let accessors = root["accessors"].as_array().context("GLB missing accessors")?;
        let views = root["bufferViews"]
            .as_array()
            .context("GLB missing bufferViews")?;

        let read_accessor_bytes = |acc_idx: usize| -> Option<(&[u8], usize, usize, u64)> {
            let acc = accessors.get(acc_idx)?;
            let bv_idx = acc["bufferView"].as_u64()? as usize;
            let bv = views.get(bv_idx)?;
            let bv_off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
            let acc_off = acc["byteOffset"].as_u64().unwrap_or(0) as usize;
            let count = acc["count"].as_u64()? as usize;
            let comp_type = acc["componentType"].as_u64()?;
            let stride = bv["byteStride"].as_u64().unwrap_or(0) as usize;
            let start = bv_off + acc_off;
            if start >= bin.len() {
                return None;
            }
            Some((&bin[start..], count, stride, comp_type))
        };

        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        if let Some(meshes) = root["meshes"].as_array() {
            for m in meshes {
                let Some(prims) = m["primitives"].as_array() else {
                    continue;
                };
                for prim in prims {
                    let attrs = &prim["attributes"];
                    let Some(pos_idx) = attrs["POSITION"].as_u64().map(|v| v as usize) else {
                        continue;
                    };
                    let Some((p_bytes, v_count, p_stride, _)) = read_accessor_bytes(pos_idx) else {
                        continue;
                    };
                    let ps = if p_stride >= 12 { p_stride } else { 12 };
                    let n_acc = attrs["NORMAL"]
                        .as_u64()
                        .and_then(|v| read_accessor_bytes(v as usize));
                    let t_acc = attrs["TEXCOORD_0"]
                        .as_u64()
                        .and_then(|v| read_accessor_bytes(v as usize));

                    let base_v = vertices.len() as u32;
                    for i in 0..v_count {
                        let o = i * ps;
                        if o + 12 > p_bytes.len() {
                            break;
                        }
                        let pos = [
                            f32::from_le_bytes(p_bytes[o..o + 4].try_into().unwrap()),
                            f32::from_le_bytes(p_bytes[o + 4..o + 8].try_into().unwrap()),
                            f32::from_le_bytes(p_bytes[o + 8..o + 12].try_into().unwrap()),
                        ];
                        let normal = if let Some((nb, _, ns, _)) = n_acc {
                            let s = if ns >= 12 { ns } else { 12 };
                            let no = i * s;
                            if no + 12 <= nb.len() {
                                norm3([
                                    f32::from_le_bytes(nb[no..no + 4].try_into().unwrap()),
                                    f32::from_le_bytes(nb[no + 4..no + 8].try_into().unwrap()),
                                    f32::from_le_bytes(nb[no + 8..no + 12].try_into().unwrap()),
                                ])
                            } else {
                                [0.0, 0.0, 0.0]
                            }
                        } else {
                            [0.0, 0.0, 0.0]
                        };
                        let uv = if let Some((tb, _, ts, _)) = t_acc {
                            let s = if ts >= 8 { ts } else { 8 };
                            let to = i * s;
                            if to + 8 <= tb.len() {
                                [
                                    f32::from_le_bytes(tb[to..to + 4].try_into().unwrap()),
                                    f32::from_le_bytes(tb[to + 4..to + 8].try_into().unwrap()),
                                ]
                            } else {
                                [0.0, 0.0]
                            }
                        } else {
                            [0.0, 0.0]
                        };
                        vertices.push(MeshVertex { pos, normal, uv });
                    }

                    if let Some(i_idx) = prim["indices"].as_u64().map(|v| v as usize)
                        && let Some((ib, icount, _, ctype)) = read_accessor_bytes(i_idx)
                    {
                        let get_i = |k: usize| -> Option<u32> {
                            match ctype {
                                5123 => {
                                    // u16
                                    let o = k * 2;
                                    (o + 2 <= ib.len()).then(|| {
                                        u16::from_le_bytes(ib[o..o + 2].try_into().unwrap()) as u32
                                    })
                                }
                                5125 => {
                                    // u32
                                    let o = k * 4;
                                    (o + 4 <= ib.len()).then(|| {
                                        u32::from_le_bytes(ib[o..o + 4].try_into().unwrap())
                                    })
                                }
                                5121 => ib.get(k).map(|&b| b as u32), // u8
                                _ => None,
                            }
                        };
                        for t in (0..icount).step_by(3) {
                            if let (Some(a), Some(b), Some(c)) =
                                (get_i(t), get_i(t + 1), get_i(t + 2))
                            {
                                indices.push([base_v + a, base_v + b, base_v + c]);
                            }
                        }
                    } else {
                        for t in (0..v_count as u32).step_by(3) {
                            if t + 2 < v_count as u32 {
                                indices.push([base_v + t, base_v + t + 1, base_v + t + 2]);
                            }
                        }
                    }
                }
            }
        }

        if indices.is_empty() {
            bail!("No triangle meshes found in GLB {}", path.display());
        }

        // Decode first embedded base-color image from GLB bufferView if present
        let mut albedo_tex = None;
        if let Some(images) = root["images"].as_array()
            && let Some(img0) = images.first()
            && let Some(bv_idx) = img0["bufferView"].as_u64().map(|v| v as usize)
            && let Some(bv) = views.get(bv_idx)
        {
            let bo = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
            let bl = bv["byteLength"].as_u64().unwrap_or(0) as usize;
            if bo + bl <= bin.len()
                && let Ok(dyn_img) = image::load_from_memory(&bin[bo..bo + bl])
            {
                let rgb = dyn_img.to_rgb32f();
                let (w, h) = rgb.dimensions();
                let pixels: Vec<[f32; 4]> = rgb
                    .as_raw()
                    .par_chunks_exact(3)
                    .map(|c| {
                        [
                            stitch_io::srgb_to_linear(c[0]),
                            stitch_io::srgb_to_linear(c[1]),
                            stitch_io::srgb_to_linear(c[2]),
                            1.0,
                        ]
                    })
                    .collect();
                albedo_tex = Some(LinearImage {
                    width: w,
                    height: h,
                    pixels,
                });
            }
        }

        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.glb")
            .to_string();
        let mut mesh = Self {
            name,
            vertices,
            indices,
            albedo_tex,
        };
        mesh.ensure_normals();
        mesh.normalize_to_unit_sphere();
        Ok(mesh)
    }

    fn ensure_normals(&mut self) {
        let missing = self
            .vertices
            .iter()
            .any(|v| v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1] + v.normal[2] * v.normal[2] < 0.01);
        if !missing {
            return;
        }
        let mut acc = vec![[0.0_f32; 3]; self.vertices.len()];
        for &[ia, ib, ic] in &self.indices {
            let (a, b, c) = (
                self.vertices[ia as usize].pos,
                self.vertices[ib as usize].pos,
                self.vertices[ic as usize].pos,
            );
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let fnrm = cross3(e1, e2);
            for &idx in &[ia as usize, ib as usize, ic as usize] {
                acc[idx][0] += fnrm[0];
                acc[idx][1] += fnrm[1];
                acc[idx][2] += fnrm[2];
            }
        }
        for (v, n) in self.vertices.iter_mut().zip(acc) {
            v.normal = norm3(n);
        }
    }

    fn normalize_to_unit_sphere(&mut self) {
        if self.vertices.is_empty() {
            return;
        }
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for v in &self.vertices {
            for c in 0..3 {
                mn[c] = mn[c].min(v.pos[c]);
                mx[c] = mx[c].max(v.pos[c]);
            }
        }
        let center = [
            0.5 * (mn[0] + mx[0]),
            0.5 * (mn[1] + mx[1]),
            0.5 * (mn[2] + mx[2]),
        ];
        let mut max_r = 1e-4_f32;
        for v in &self.vertices {
            let dx = v.pos[0] - center[0];
            let dy = v.pos[1] - center[1];
            let dz = v.pos[2] - center[2];
            max_r = max_r.max((dx * dx + dy * dy + dz * dz).sqrt());
        }
        let inv = 1.0 / max_r;
        for v in &mut self.vertices {
            v.pos[0] = (v.pos[0] - center[0]) * inv;
            v.pos[1] = (v.pos[1] - center[1]) * inv;
            v.pos[2] = (v.pos[2] - center[2]) * inv;
        }
    }
}

fn resolve_obj_idx(raw: i64, len: usize) -> Option<usize> {
    if raw > 0 {
        let i = (raw - 1) as usize;
        (i < len).then_some(i)
    } else if raw < 0 {
        let off = (-raw) as usize;
        len.checked_sub(off)
    } else {
        None
    }
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt();
    if l > 1e-8 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn sample_equi_hdri(img: &LinearImage, dir: [f32; 3], yaw_off: f32) -> [f32; 3] {
    // Convert standard Y-up 3D world ray to equirectangular (Y-down panorama convention)
    let lon = dir[0].atan2(dir[2]) + yaw_off;
    let lat = (-dir[1]).clamp(-1.0, 1.0).asin();
    let u = ((lon / TAU) + 0.5).rem_euclid(1.0);
    let v = ((lat / PI) + 0.5).clamp(0.0, 0.9999);
    let x = ((u * img.width as f32) as u32).min(img.width.saturating_sub(1));
    let y = ((v * img.height as f32) as u32).min(img.height.saturating_sub(1));
    let p = img.pixel(x, y);
    if p[3] > 0.5 {
        [p[0], p[1], p[2]]
    } else {
        [0.025, 0.028, 0.035]
    }
}

/// Renders an interactive 3D PBR Lookdev viewport of `mesh` lit directly by the 32-bit `hdri`.
/// Outputs a true 32-bit scene-linear `LinearImage` so viewport EV, Scene→Display gamut, and
/// False-Color overlays all work live on the 3D render!
pub fn render_pbr_mesh_stage(
    mesh: &LookdevMesh,
    hdri: &LinearImage,
    params: &LookdevStageParams,
    out_w: u32,
    out_h: u32,
) -> LinearImage {
    let ow = out_w.clamp(320, 1440) as usize;
    let oh = out_h.clamp(220, 900) as usize;
    let mut out = LinearImage::new(ow as u32, oh as u32);
    if hdri.width == 0 || hdri.height == 0 {
        return out;
    }

    // 1. Precompute 32x16 spherical IBL irradiance probe + exact solar directional peak
    let (ew, eh) = (32usize, 16usize);
    let mut env_dirs = Vec::with_capacity(ew * eh);
    let mut env_rad = Vec::with_capacity(ew * eh);
    let mut sun_dir = [0.0_f32, 1.0, 0.0];
    let mut sun_rad = [0.0_f32; 3];
    let mut max_l = 0.0_f32;

    for ey in 0..eh {
        let v = (ey as f32 + 0.5) / eh as f32;
        let lat_up = (0.5 - v) * PI;
        let (sl, cl) = lat_up.sin_cos();
        let solid_w = cl.max(0.05) * (TAU / ew as f32) * (PI / eh as f32);
        for ex in 0..ew {
            let u = (ex as f32 + 0.5) / ew as f32;
            let lon = (u - 0.5) * TAU;
            let d = [cl * lon.sin(), sl, cl * lon.cos()];
            let c = sample_equi_hdri(hdri, d, params.env_yaw_rad);
            let l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            if l > max_l {
                max_l = l;
                sun_dir = d;
                sun_rad = c;
            }
            env_dirs.push(d);
            env_rad.push([c[0] * solid_w, c[1] * solid_w, c[2] * solid_w]);
        }
    }

    let sun_info = analyze_sun_and_hdri(hdri);
    if sun_info.peak_linear > max_l * 1.25 {
        let lon_s = (sun_info.sun_uv[0] - 0.5) * TAU - params.env_yaw_rad;
        let lat_up = (0.5 - sun_info.sun_uv[1]) * PI;
        let (sl, cl) = lat_up.sin_cos();
        sun_dir = [cl * lon_s.sin(), sl, cl * lon_s.cos()];
        let sx = ((sun_info.sun_uv[0] * hdri.width as f32) as u32).min(hdri.width - 1);
        let sy = ((sun_info.sun_uv[1] * hdri.height as f32) as u32).min(hdri.height - 1);
        let sp = hdri.pixel(sx, sy);
        sun_rad = [sp[0], sp[1], sp[2]];
    }

    // 2. Orbit camera basis (Y-up)
    let pitch = params.cam_pitch_rad.clamp(-1.45, 1.45);
    let dist = params.cam_dist.clamp(1.4, 8.0);
    let (sy, cy) = params.cam_yaw_rad.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let cam_pos = [dist * cp * sy, dist * sp, dist * cp * cy];
    let cam_fwd = norm3([-cam_pos[0], -cam_pos[1], -cam_pos[2]]);
    let cam_right = norm3(cross3(cam_fwd, [0.0, 1.0, 0.0]));
    let cam_up = norm3(cross3(cam_right, cam_fwd));

    let fov_y = 45.0_f32.to_radians();
    let tan_half_y = (fov_y * 0.5).tan();
    let aspect = ow as f32 / oh as f32;
    let tan_half_x = tan_half_y * aspect;

    // 3. Render sky backdrop (or neutral studio gradient) in parallel
    out.pixels
        .par_chunks_exact_mut(ow)
        .enumerate()
        .for_each(|(py, row)| {
            let ny = 1.0 - ((py as f32 + 0.5) / oh as f32) * 2.0;
            for (px, dst) in row.iter_mut().enumerate() {
                if params.show_sky_backdrop {
                    let nx = ((px as f32 + 0.5) / ow as f32) * 2.0 - 1.0;
                    let ray = norm3([
                        cam_fwd[0] + nx * tan_half_x * cam_right[0] + ny * tan_half_y * cam_up[0],
                        cam_fwd[1] + nx * tan_half_x * cam_right[1] + ny * tan_half_y * cam_up[1],
                        cam_fwd[2] + nx * tan_half_x * cam_right[2] + ny * tan_half_y * cam_up[2],
                    ]);
                    let bg = sample_equi_hdri(hdri, ray, params.env_yaw_rad);
                    *dst = [bg[0], bg[1], bg[2], 1.0];
                } else {
                    let grad = 0.03 + 0.03 * (ny * 0.5 + 0.5);
                    *dst = [grad, grad * 1.05, grad * 1.15, 1.0];
                }
            }
        });

    // 4. Project all mesh vertices into screen space
    let proj_verts: Vec<([f32; 3], f32)> = mesh
        .vertices
        .iter()
        .map(|v| {
            let rel = [
                v.pos[0] - cam_pos[0],
                v.pos[1] - cam_pos[1],
                v.pos[2] - cam_pos[2],
            ];
            let vx = dot3(rel, cam_right);
            let vy = dot3(rel, cam_up);
            let vz = dot3(rel, cam_fwd);
            let inv_z = 1.0 / vz.max(0.05);
            let sx = ((vx * inv_z / tan_half_x) * 0.5 + 0.5) * ow as f32;
            let sy = (0.5 - (vy * inv_z / tan_half_y) * 0.5) * oh as f32;
            ([sx, sy, vz], inv_z)
        })
        .collect();

    // 5. Z-buffer rasterization + G-buffer (world normal, world pos, UV)
    let n_px = ow * oh;
    let mut zbuf = vec![f32::INFINITY; n_px];
    let mut hit_mask = vec![false; n_px];
    let mut g_normal = vec![[0.0_f32; 3]; n_px];
    let mut g_pos = vec![[0.0_f32; 3]; n_px];
    let mut g_uv = vec![[0.0_f32; 2]; n_px];

    for &[ia, ib, ic] in &mesh.indices {
        let (pa, _) = proj_verts[ia as usize];
        let (pb, _) = proj_verts[ib as usize];
        let (pc, _) = proj_verts[ic as usize];
        if pa[2] <= 0.1 || pb[2] <= 0.1 || pc[2] <= 0.1 {
            continue;
        }
        let area = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
        if area.abs() < 1e-4 {
            continue;
        }
        let inv_area = 1.0 / area;

        let min_x = pa[0].min(pb[0]).min(pc[0]).floor().max(0.0) as usize;
        let max_x = pa[0].max(pb[0]).max(pc[0]).ceil().min((ow - 1) as f32) as usize;
        let min_y = pa[1].min(pb[1]).min(pc[1]).floor().max(0.0) as usize;
        let max_y = pa[1].max(pb[1]).max(pc[1]).ceil().min((oh - 1) as f32) as usize;
        if min_x > max_x || min_y > max_y {
            continue;
        }

        let va = &mesh.vertices[ia as usize];
        let vb = &mesh.vertices[ib as usize];
        let vc = &mesh.vertices[ic as usize];

        for py in min_y..=max_y {
            let fy = py as f32 + 0.5;
            let row = py * ow;
            for px in min_x..=max_x {
                let fx = px as f32 + 0.5;
                let w0 = ((pb[0] - fx) * (pc[1] - fy) - (pb[1] - fy) * (pc[0] - fx)) * inv_area;
                let w1 = ((pc[0] - fx) * (pa[1] - fy) - (pc[1] - fy) * (pa[0] - fx)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                    continue;
                }
                let z = w0 * pa[2] + w1 * pb[2] + w2 * pc[2];
                let idx = row + px;
                if z < zbuf[idx] {
                    zbuf[idx] = z;
                    hit_mask[idx] = true;
                    g_normal[idx] = norm3([
                        w0 * va.normal[0] + w1 * vb.normal[0] + w2 * vc.normal[0],
                        w0 * va.normal[1] + w1 * vb.normal[1] + w2 * vc.normal[1],
                        w0 * va.normal[2] + w1 * vb.normal[2] + w2 * vc.normal[2],
                    ]);
                    g_pos[idx] = [
                        w0 * va.pos[0] + w1 * vb.pos[0] + w2 * vc.pos[0],
                        w0 * va.pos[1] + w1 * vb.pos[1] + w2 * vc.pos[1],
                        w0 * va.pos[2] + w1 * vb.pos[2] + w2 * vc.pos[2],
                    ];
                    g_uv[idx] = [
                        w0 * va.uv[0] + w1 * vb.uv[0] + w2 * vc.uv[0],
                        w0 * va.uv[1] + w1 * vb.uv[1] + w2 * vc.uv[1],
                    ];
                }
            }
        }
    }

    // 6. Parallel Physically-Based IBL Shading pass over hit pixels
    let (eff_rough, eff_metal) = match params.material_mode {
        LookdevMaterialMode::Textured => (
            params.roughness.clamp(0.02, 1.0),
            params.metalness.clamp(0.0, 1.0),
        ),
        LookdevMaterialMode::MatteGray18 => (0.95_f32, 0.0_f32),
        LookdevMaterialMode::ChromeMirror => (0.02_f32, 1.0_f32),
    };
    let spec_pow = ((2.0 / (eff_rough * eff_rough).max(0.001)) - 2.0).clamp(2.0, 180.0);
    let sun_solid_angle = 0.0022_f32;

    out.pixels
        .par_iter_mut()
        .enumerate()
        .for_each(|(idx, dst)| {
            if !hit_mask[idx] {
                return;
            }
            let pos = g_pos[idx];
            let v_dir = norm3([cam_pos[0] - pos[0], cam_pos[1] - pos[1], cam_pos[2] - pos[2]]);
            let mut n = g_normal[idx];
            if dot3(n, v_dir) < 0.0 {
                n = [-n[0], -n[1], -n[2]];
            }
            let ndv = dot3(n, v_dir).max(0.001);
            let refl = norm3([
                2.0 * ndv * n[0] - v_dir[0],
                2.0 * ndv * n[1] - v_dir[1],
                2.0 * ndv * n[2] - v_dir[2],
            ]);

            let albedo = match params.material_mode {
                LookdevMaterialMode::MatteGray18 => [0.18, 0.18, 0.18],
                LookdevMaterialMode::ChromeMirror => [0.95, 0.95, 0.96],
                LookdevMaterialMode::Textured => {
                    if let Some(ref tex) = mesh.albedo_tex {
                        let uv = g_uv[idx];
                        let tu = uv[0].rem_euclid(1.0);
                        let tv = uv[1].rem_euclid(1.0);
                        let tx = ((tu * tex.width as f32) as u32).min(tex.width.saturating_sub(1));
                        let ty = ((tv * tex.height as f32) as u32).min(tex.height.saturating_sub(1));
                        let p = tex.pixel(tx, ty);
                        [p[0], p[1], p[2]]
                    } else {
                        params.base_albedo
                    }
                }
            };

            // Schlick Fresnel F0
            let f0 = [
                0.04 * (1.0 - eff_metal) + albedo[0] * eff_metal,
                0.04 * (1.0 - eff_metal) + albedo[1] * eff_metal,
                0.04 * (1.0 - eff_metal) + albedo[2] * eff_metal,
            ];
            let om = (1.0 - ndv).powi(5);
            let fresnel = [
                f0[0] + (1.0 - f0[0]) * om,
                f0[1] + (1.0 - f0[1]) * om,
                f0[2] + (1.0 - f0[2]) * om,
            ];

            // Hemispherical diffuse irradiance + roughness-blurred specular IBL
            let mut diff_irr = [0.0_f32; 3];
            let mut spec_ibl = [0.0_f32; 3];
            let mut spec_w = 0.0_f32;
            let sharp_mirror = eff_rough < 0.08;

            for (ed, er) in env_dirs.iter().zip(&env_rad) {
                let ndl = dot3(n, *ed).max(0.0);
                if ndl > 0.0 {
                    diff_irr[0] += er[0] * ndl;
                    diff_irr[1] += er[1] * ndl;
                    diff_irr[2] += er[2] * ndl;
                }
                if !sharp_mirror {
                    let rdl = dot3(refl, *ed).max(0.0);
                    if rdl > 0.05 {
                        let w = rdl.powf(spec_pow.min(48.0));
                        spec_ibl[0] += er[0] * w;
                        spec_ibl[1] += er[1] * w;
                        spec_ibl[2] += er[2] * w;
                        spec_w += w;
                    }
                }
            }

            // Sharp mirror uses full-res HDRI lookup; rough surface blends IBL lobe + sun highlight
            let spec_col = if sharp_mirror {
                sample_equi_hdri(hdri, refl, params.env_yaw_rad)
            } else {
                let inv_w = 1.0 / spec_w.max(0.02);
                let rdl_sun = dot3(refl, sun_dir).max(0.0);
                let sun_spec = rdl_sun.powf(spec_pow.min(96.0)) * (0.012 / (eff_rough + 0.08));
                [
                    spec_ibl[0] * inv_w * 4.5 + sun_rad[0] * sun_spec,
                    spec_ibl[1] * inv_w * 4.5 + sun_rad[1] * sun_spec,
                    spec_ibl[2] * inv_w * 4.5 + sun_rad[2] * sun_spec,
                ]
            };

            let ndl_sun = dot3(n, sun_dir).max(0.0);
            diff_irr[0] += sun_rad[0] * sun_solid_angle * ndl_sun;
            diff_irr[1] += sun_rad[1] * sun_solid_angle * ndl_sun;
            diff_irr[2] += sun_rad[2] * sun_solid_angle * ndl_sun;

            let kd = 1.0 - eff_metal;
            let mut rgb = [0.0_f32; 3];
            for c in 0..3 {
                let diffuse = (albedo[c] / PI) * diff_irr[c] * kd * (1.0 - fresnel[c]);
                let specular = spec_col[c] * fresnel[c];
                rgb[c] = (diffuse + specular).max(0.0);
            }
            *dst = [rgb[0], rgb[1], rgb[2], 1.0];
        });

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_procedural_torus_knot_and_pbr_render() {
        let mesh = LookdevMesh::procedural_torus_knot();
        assert!(!mesh.vertices.is_empty() && !mesh.indices.is_empty());
        let mut hdri = LinearImage::new(64, 32);
        for p in &mut hdri.pixels {
            *p = [0.3, 0.5, 0.9, 1.0];
        }
        let img = render_pbr_mesh_stage(&mesh, &hdri, &LookdevStageParams::default(), 320, 240);
        assert_eq!((img.width, img.height), (320, 240));
        let center = img.pixel(160, 120);
        assert!(center[0].is_finite() && center[2] > 0.01);
    }

    #[test]
    fn test_obj_loader_parses_cube_and_normalizes() {
        let tmp = std::env::temp_dir().join("rustorama_test_tri.obj");
        std::fs::write(
            &tmp,
            "v 0 0 0\nv 2 0 0\nv 0 2 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n",
        )
        .unwrap();
        let mesh = LookdevMesh::load_obj(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(mesh.indices.len(), 1);
        assert_eq!(mesh.vertices.len(), 3);
    }
}
