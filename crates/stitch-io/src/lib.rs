//! Carbon scene-linear RGBA32F image I/O, EXIF metadata extraction, HDR bracket merging,
//! 32-bit float EXR/HDR export, 16-bit TIFF, layered PSD, and ACES Filmic PNG preview export.

pub mod denoise;
pub mod focus_stack;
pub mod psd;

use anyhow::{Context, Result, ensure};
use exr::prelude as exr_io;
use image::{DynamicImage, Rgb, RgbImage};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

/// Row-major scene-linear RGBA32F image buffer.
#[derive(Debug, Clone)]
pub struct LinearImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 4]>,
}

impl LinearImage {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            pixels: vec![[0.0, 0.0, 0.0, 0.0]; (width as usize) * (height as usize)],
        }
    }

    #[inline]
    pub fn pixel(&self, x: u32, y: u32) -> [f32; 4] {
        self.pixels[(y as usize) * (self.width as usize) + (x as usize)]
    }

    #[inline]
    pub fn set_pixel(&mut self, x: u32, y: u32, rgba: [f32; 4]) {
        self.pixels[(y as usize) * (self.width as usize) + (x as usize)] = rgba;
    }

    /// Generates an auto-exposed, tone-mapped luminance proxy downsampled so `max(w, h) <= max_edge`
    /// for reliable DoG/RootSIFT feature extraction across both LDR JPEGs and dark linear DNG/RAWs.
    pub fn to_luminance_proxy(&self, max_edge: u32) -> (u32, u32, Vec<f32>) {
        // Auto-normalize exposure using 90th-percentile linear luminance so dark linear DNG/RAW
        // and underexposed HDR brackets still produce rich full-contrast [0, 1] feature proxies.
        let mut samples = Vec::with_capacity((self.pixels.len() / 16).max(64));
        for p in self.pixels.iter().step_by(16) {
            let l = linear_luma(*p);
            if l.is_finite() && l > 1e-6 {
                samples.push(l);
            }
        }
        let norm_scale = if samples.len() >= 16 {
            samples.sort_by(|a, b| a.total_cmp(b));
            let p90 = samples[(samples.len() * 9) / 10].max(1e-4);
            // Map 90th percentile to ~1.5 linear so midtones sit right in the sweet spot of Reinhard
            1.5 / p90
        } else {
            1.0
        };

        let longest = self.width.max(self.height);
        let scale = if longest > max_edge {
            (max_edge as f64) / (longest as f64)
        } else {
            1.0
        };
        let out_w = ((self.width as f64 * scale).round() as u32).max(1);
        let out_h = ((self.height as f64 * scale).round() as u32).max(1);

        let inv_x = self.width as f64 / out_w as f64;
        let inv_y = self.height as f64 / out_h as f64;

        let data: Vec<f32> = (0..out_h)
            .into_par_iter()
            .flat_map(|y| {
                let sy = ((y as f64 + 0.5) * inv_y - 0.5).clamp(0.0, (self.height - 1) as f64);
                let y0 = sy.floor() as u32;
                let y1 = (y0 + 1).min(self.height - 1);
                let fy = (sy - y0 as f64) as f32;

                (0..out_w)
                    .map(|x| {
                        let sx =
                            ((x as f64 + 0.5) * inv_x - 0.5).clamp(0.0, (self.width - 1) as f64);
                        let x0 = sx.floor() as u32;
                        let x1 = (x0 + 1).min(self.width - 1);
                        let fx = (sx - x0 as f64) as f32;

                        let l00 = linear_luma(self.pixel(x0, y0));
                        let l10 = linear_luma(self.pixel(x1, y0));
                        let l01 = linear_luma(self.pixel(x0, y1));
                        let l11 = linear_luma(self.pixel(x1, y1));

                        let l = ((l00 * (1.0 - fx) + l10 * fx) * (1.0 - fy)
                            + (l01 * (1.0 - fx) + l11 * fx) * fy)
                            * norm_scale;
                        let compressed = l.max(0.0) / (1.0 + l.max(0.0));
                        compressed.powf(0.45)
                    })
                    .collect::<Vec<f32>>()
            })
            .collect();

        (out_w, out_h, data)
    }

    /// Crops a sub-rectangle `[x0, y0, w, h]` clamped to image bounds.
    pub fn crop_subrect(&self, x0: u32, y0: u32, w: u32, h: u32) -> Vec<[f32; 4]> {
        let mut out = Vec::with_capacity((w as usize) * (h as usize));
        for dy in 0..h {
            let y = (y0 + dy).min(self.height - 1) as usize;
            let row_start = y * (self.width as usize);
            for dx in 0..w {
                let x = (x0 + dx).min(self.width - 1) as usize;
                out.push(self.pixels[row_start + x]);
            }
        }
        out
    }

    /// Auto-crops to the tight bounding box of valid pixels (`alpha > 0.5`) with optional padding.
    pub fn crop_valid_bounds(&self, pad: u32) -> LinearImage {
        let mut min_x = self.width;
        let mut min_y = self.height;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        let mut found = false;

        for y in 0..self.height {
            let row = (y as usize) * (self.width as usize);
            for x in 0..self.width {
                if self.pixels[row + x as usize][3] > 0.5 {
                    found = true;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                }
            }
        }
        if !found {
            return self.clone();
        }
        let x0 = min_x.saturating_sub(pad);
        let y0 = min_y.saturating_sub(pad);
        let x1 = (max_x + pad).min(self.width - 1);
        let y1 = (max_y + pad).min(self.height - 1);
        let cw = x1 - x0 + 1;
        let ch = y1 - y0 + 1;
        LinearImage {
            width: cw,
            height: ch,
            pixels: self.crop_subrect(x0, y0, cw, ch),
        }
    }

    /// Tone-maps this linear image in parallel to 8-bit RGBA bytes using separate
    /// `scene_gamut` (source color primaries) and `display_gamut` (target display primaries & EOTF).
    pub fn to_tonemapped_rgba8_gamuts(
        &self,
        exposure_ev: f32,
        scene_gamut: SceneGamut,
        display_gamut: ToneMapMode,
    ) -> Vec<u8> {
        let gain = 2.0_f32.powf(exposure_ev);
        let mut out = vec![0u8; self.pixels.len() * 4];
        out.par_chunks_exact_mut(4)
            .zip(self.pixels.par_iter())
            .for_each(|(dst, p)| {
                let mut rgb = [
                    (p[0] * gain).max(0.0),
                    (p[1] * gain).max(0.0),
                    (p[2] * gain).max(0.0),
                ];
                // 1. Convert from selected Scene Working Gamut -> Linear sRGB/Rec.709 reference
                rgb = match scene_gamut {
                    SceneGamut::LinearSrgb => rgb,
                    SceneGamut::AcesCg => [
                        (1.70505 * rgb[0] - 0.62179 * rgb[1] - 0.08326 * rgb[2]).max(0.0),
                        (-0.13026 * rgb[0] + 1.14080 * rgb[1] - 0.01055 * rgb[2]).max(0.0),
                        (-0.02400 * rgb[0] - 0.12897 * rgb[1] + 1.15297 * rgb[2]).max(0.0),
                    ],
                    SceneGamut::Rec2020 => [
                        (1.66050 * rgb[0] - 0.58764 * rgb[1] - 0.07285 * rgb[2]).max(0.0),
                        (-0.12455 * rgb[0] + 1.13290 * rgb[1] - 0.00835 * rgb[2]).max(0.0),
                        (-0.01815 * rgb[0] - 0.10058 * rgb[1] + 1.11873 * rgb[2]).max(0.0),
                    ],
                };
                // 2. Convert Linear sRGB -> Target Display Gamut & Transfer Function (EOTF)
                let out_rgb = match display_gamut {
                    ToneMapMode::LinearClamp => [
                        rgb[0].clamp(0.0, 1.0),
                        rgb[1].clamp(0.0, 1.0),
                        rgb[2].clamp(0.0, 1.0),
                    ],
                    ToneMapMode::Srgb => [
                        linear_to_srgb(rgb[0].clamp(0.0, 1.0)),
                        linear_to_srgb(rgb[1].clamp(0.0, 1.0)),
                        linear_to_srgb(rgb[2].clamp(0.0, 1.0)),
                    ],
                    ToneMapMode::DisplayP3 => {
                        // Linear sRGB -> Linear Display P3 matrix, then sRGB/P3 transfer curve
                        let pr = (0.82246 * rgb[0] + 0.17754 * rgb[1]).clamp(0.0, 1.0);
                        let pg = (0.03319 * rgb[0] + 0.96681 * rgb[1]).clamp(0.0, 1.0);
                        let pb = (0.01708 * rgb[0] + 0.07240 * rgb[1] + 0.91052 * rgb[2]).clamp(0.0, 1.0);
                        [linear_to_srgb(pr), linear_to_srgb(pg), linear_to_srgb(pb)]
                    }
                    ToneMapMode::AcesFilmic => [
                        linear_to_srgb(aces_filmic(rgb[0])),
                        linear_to_srgb(aces_filmic(rgb[1])),
                        linear_to_srgb(aces_filmic(rgb[2])),
                    ],
                    ToneMapMode::Reinhard => [
                        linear_to_srgb(rgb[0] / (1.0 + rgb[0])),
                        linear_to_srgb(rgb[1] / (1.0 + rgb[1])),
                        linear_to_srgb(rgb[2] / (1.0 + rgb[2])),
                    ],
                };
                dst[0] = (out_rgb[0] * 255.0).round() as u8;
                dst[1] = (out_rgb[1] * 255.0).round() as u8;
                dst[2] = (out_rgb[2] * 255.0).round() as u8;
                dst[3] = 255;
            });
        out
    }

    /// Tone-maps this linear image in parallel to 8-bit RGBA bytes using Linear sRGB scene gamut.
    pub fn to_tonemapped_rgba8(&self, exposure_ev: f32, mode: ToneMapMode) -> Vec<u8> {
        self.to_tonemapped_rgba8_gamuts(exposure_ev, SceneGamut::LinearSrgb, mode)
    }

    /// Generates a fast tone-mapped RGBA8 thumbnail fitting within `(max_w, max_h)`.
    pub fn to_thumbnail_rgba8(&self, max_w: u32, max_h: u32) -> (u32, u32, Vec<u8>) {
        let sx = max_w as f64 / self.width.max(1) as f64;
        let sy = max_h as f64 / self.height.max(1) as f64;
        let scale = sx.min(sy).min(1.0);
        let tw = ((self.width as f64 * scale).round() as u32).max(1);
        let th = ((self.height as f64 * scale).round() as u32).max(1);
        let mut out = vec![0u8; (tw * th * 4) as usize];
        for y in 0..th {
            let src_y = ((y as f64 + 0.5) * self.height as f64 / th as f64)
                .floor()
                .clamp(0.0, (self.height - 1) as f64) as u32;
            for x in 0..tw {
                let src_x = ((x as f64 + 0.5) * self.width as f64 / tw as f64)
                    .floor()
                    .clamp(0.0, (self.width - 1) as f64) as u32;
                let p = self.pixel(src_x, src_y);
                let idx = ((y * tw + x) * 4) as usize;
                out[idx] = (linear_to_srgb(aces_filmic(p[0])) * 255.0).round() as u8;
                out[idx + 1] = (linear_to_srgb(aces_filmic(p[1])) * 255.0).round() as u8;
                out[idx + 2] = (linear_to_srgb(aces_filmic(p[2])) * 255.0).round() as u8;
                out[idx + 3] = 255;
            }
        }
        (tw, th, out)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SceneGamut {
    #[default]
    LinearSrgb,
    AcesCg,
    Rec2020,
}

impl SceneGamut {
    pub const ALL: [SceneGamut; 3] = [
        SceneGamut::LinearSrgb,
        SceneGamut::AcesCg,
        SceneGamut::Rec2020,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::LinearSrgb => "Linear",
            Self::AcesCg => "ACEScg",
            Self::Rec2020 => "Rec.2020",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToneMapMode {
    LinearClamp,
    #[default]
    Srgb,
    DisplayP3,
    AcesFilmic,
    Reinhard,
}

impl ToneMapMode {
    pub const ALL: [ToneMapMode; 5] = [
        ToneMapMode::Srgb,
        ToneMapMode::DisplayP3,
        ToneMapMode::LinearClamp,
        ToneMapMode::AcesFilmic,
        ToneMapMode::Reinhard,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::LinearClamp => "Linear (1.0)",
            Self::Srgb => "sRGB (2.2)",
            Self::DisplayP3 => "Display P3",
            Self::AcesFilmic => "ACES Filmic",
            Self::Reinhard => "Reinhard",
        }
    }
}

#[inline]
pub fn linear_luma(rgba: [f32; 4]) -> f32 {
    0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
}

/// Exact IEC 61966-2-1 sRGB -> scene-linear float conversion.
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Exact IEC 61966-2-1 scene-linear -> sRGB float conversion.
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Narkowicz ACES Filmic tone mapping curve for display previews.
#[inline]
pub fn aces_filmic(x: f32) -> f32 {
    let x = x.max(0.0);
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
}

#[derive(Debug, Clone, Default)]
pub struct ExifMetadata {
    pub focal_length_mm: Option<f64>,
    pub focal_length_35mm: Option<f64>,
    pub exposure_time_s: Option<f64>,
    pub f_number: Option<f64>,
    pub iso: Option<f64>,
    pub orientation: Option<u32>,
}

/// Reads camera EXIF metadata if present; gracefully returns default fields if unavailable.
pub fn read_exif(path: &Path) -> ExifMetadata {
    let mut meta = ExifMetadata::default();
    let Ok(file) = File::open(path) else {
        return meta;
    };
    let mut reader = BufReader::new(file);
    let Ok(exif) = exif::Reader::new().read_from_container(&mut reader) else {
        return meta;
    };

    let get_rational = |tag: exif::Tag| -> Option<f64> {
        let field = exif.get_field(tag, exif::In::PRIMARY)?;
        match &field.value {
            exif::Value::Rational(v) if !v.is_empty() && v[0].denom != 0 => {
                Some(v[0].num as f64 / v[0].denom as f64)
            }
            exif::Value::SRational(v) if !v.is_empty() && v[0].denom != 0 => {
                Some(v[0].num as f64 / v[0].denom as f64)
            }
            _ => None,
        }
    };

    let get_u32 = |tag: exif::Tag| -> Option<u32> {
        exif.get_field(tag, exif::In::PRIMARY)
            .and_then(|f| f.value.get_uint(0))
    };

    meta.focal_length_mm = get_rational(exif::Tag::FocalLength);
    meta.focal_length_35mm = get_u32(exif::Tag::FocalLengthIn35mmFilm).map(|v| v as f64);
    meta.exposure_time_s = get_rational(exif::Tag::ExposureTime);
    meta.f_number = get_rational(exif::Tag::FNumber);
    meta.iso = get_u32(exif::Tag::PhotographicSensitivity).map(|v| v as f64);
    meta.orientation = get_u32(exif::Tag::Orientation);
    meta
}

/// Estimates initial focal length in pixels from EXIF metadata, falling back to ~50° HFOV.
pub fn estimate_focal_px(meta: &ExifMetadata, width: u32, height: u32) -> f64 {
    let long_edge = width.max(height) as f64;
    if let Some(f35) = meta.focal_length_35mm
        && f35 > 1.0
    {
        return f35 * (long_edge / 36.0);
    }
    // If only physical focal length is available, assume standard 36mm full-frame or ~24mm APS-C heuristic (36mm)
    if let Some(f_mm) = meta.focal_length_mm
        && f_mm > 1.0
    {
        return f_mm * (long_edge / 36.0);
    }
    // Fallback: 50 degrees horizontal FOV
    let hfov = 50.0_f64.to_radians();
    (width as f64 * 0.5) / (hfov * 0.5).tan()
}

fn apply_exif_orientation(img: DynamicImage, orientation: Option<u32>) -> DynamicImage {
    match orientation.unwrap_or(1) {
        2 => img.fliph(),
        3 => img.rotate180(),
        4 => img.flipv(),
        5 => img.rotate90().fliph(),
        6 => img.rotate90(),
        7 => img.rotate270().fliph(),
        8 => img.rotate270(),
        _ => img,
    }
}

/// Loads an EXR, Radiance `.hdr` (RGBE), or LDR (JPEG/PNG/TIFF/WebP converted sRGB -> linear float) image.
pub fn load_linear_image(path: &Path) -> Result<LinearImage> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "exr" {
        let img = exr_io::read_first_rgba_layer_from_file(
            path,
            |resolution, _| LinearImage::new(resolution.width() as u32, resolution.height() as u32),
            |buffer, position, (r, g, b, a): (f32, f32, f32, f32)| {
                buffer.set_pixel(position.x() as u32, position.y() as u32, [r, g, b, a]);
            },
        )
        .with_context(|| format!("Failed to read EXR {}", path.display()))?;
        return Ok(img.layer_data.channel_data.pixels);
    }

    if ext == "hdr" {
        return load_radiance_hdr(path);
    }

    if is_raw_extension(&ext) {
        return load_raw_linear(path);
    }

    if heic_native::is_heic_extension(&ext) {
        let decoded = heic_native::decode_heic_file(path)?;
        let pixels: Vec<[f32; 4]> = decoded
            .rgba8
            .par_chunks_exact(4)
            .map(|c| {
                [
                    srgb_to_linear(c[0] as f32 / 255.0),
                    srgb_to_linear(c[1] as f32 / 255.0),
                    srgb_to_linear(c[2] as f32 / 255.0),
                    1.0,
                ]
            })
            .collect();
        return Ok(LinearImage {
            width: decoded.width,
            height: decoded.height,
            pixels,
        });
    }

    let meta = read_exif(path);
    let dyn_img = image::open(path).with_context(|| format!("Failed to load {}", path.display()))?;
    let oriented = apply_exif_orientation(dyn_img, meta.orientation);
    let rgb = oriented.to_rgb32f();
    let (w, h) = rgb.dimensions();
    let raw = rgb.as_raw();

    let pixels: Vec<[f32; 4]> = raw
        .par_chunks_exact(3)
        .map(|c| {
            [
                srgb_to_linear(c[0]),
                srgb_to_linear(c[1]),
                srgb_to_linear(c[2]),
                1.0,
            ]
        })
        .collect();

    Ok(LinearImage {
        width: w,
        height: h,
        pixels,
    })
}

/// Returns true for DNG and common camera RAW file extensions supported by `rawler`.
pub fn is_raw_extension(ext_lower: &str) -> bool {
    matches!(
        ext_lower,
        "dng" | "arw" | "cr2" | "cr3" | "nef" | "nrw" | "raf" | "orf" | "rw2" | "pef" | "srw"
            | "iiq" | "3fr" | "dcr" | "kdc" | "mrw" | "erf" | "mef"
    )
}

/// Parses and applies DNG `OpcodeList2` (tag `51009`, e.g., `MapPolynomial` ID 8 and `MapTable` ID 7)
/// onto a rescaled `[0.0, 1.0]` `rawler::RawImage`.
///
/// Adobe Lightroom / DNG Converter Lossy JPEG DNGs (`Compression = 34892`, `LinearRaw`) encode
/// 8-bit perceptual cubic-curved tiles with per-channel normalization and store the exact inverse
/// linearization polynomial in `OpcodeList2`. `rawler 0.7` does not execute `OpcodeList2`, so
/// applying it here restores exact linear light and eliminates green/magenta/noisy casts.
fn apply_dng_opcode_list2(path: &Path, raw_img: &mut rawler::RawImage) {
    use rawler::formats::tiff::reader::TiffReader;
    use rawler::formats::tiff::{GenericTiffReader, Value};
    use rawler::rawsource::RawSource;

    let Ok(rs) = RawSource::new(path) else {
        return;
    };
    let Ok(tiff) = GenericTiffReader::new(&mut rs.reader(), 0, 0, None, &[]) else {
        return;
    };

    // Locate the full-resolution raw IFD carrying tag 51009 (OpcodeList2).
    let mut opcode_bytes: Option<&[u8]> = None;
    fn check_ifd(ifd: &rawler::formats::tiff::IFD) -> Option<&[u8]> {
        let entry = ifd.get_entry(51009)?;
        match &entry.value {
            Value::Undefined(b) | Value::Byte(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    if let Some(subs) = tiff.root_ifd().sub_ifds().get(&330) {
        for sub in subs {
            let is_full = sub
                .get_entry(254)
                .map(|e| e.force_usize(0) == 0)
                .unwrap_or(false);
            let dims_match = sub
                .get_entry(256)
                .map(|e| e.force_usize(0) == raw_img.width)
                .unwrap_or(false)
                && sub
                    .get_entry(257)
                    .map(|e| e.force_usize(0) == raw_img.height)
                    .unwrap_or(false);
            if (is_full || dims_match)
                && let Some(b) = check_ifd(sub)
            {
                opcode_bytes = Some(b);
                break;
            }
        }
    }
    if opcode_bytes.is_none() {
        opcode_bytes = check_ifd(tiff.root_ifd());
    }

    let Some(bytes) = opcode_bytes else {
        return;
    };
    if bytes.len() < 4 {
        return;
    }

    let rawler::RawImageData::Float(ref mut buf) = raw_img.data else {
        return;
    };

    let width = raw_img.width;
    let height = raw_img.height;
    let cpp = raw_img.cpp;
    let row_stride = width * cpp;
    if buf.len() < height * row_stride {
        return;
    }

    let count = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let mut pos = 4usize;

    for _ in 0..count {
        if pos + 16 > bytes.len() {
            break;
        }
        let id = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap());
        let dlen = u32::from_be_bytes(bytes[pos + 12..pos + 16].try_into().unwrap()) as usize;
        pos += 16;
        if pos + dlen > bytes.len() {
            break;
        }
        let data = &bytes[pos..pos + dlen];
        pos += dlen;

        match id {
            // MapPolynomial (DNG 1.3+, ID = 8)
            8 if data.len() >= 36 => {
                let top = (u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize).min(height);
                let left = (u32::from_be_bytes(data[4..8].try_into().unwrap()) as usize).min(width);
                let bottom =
                    (u32::from_be_bytes(data[8..12].try_into().unwrap()) as usize).min(height);
                let right =
                    (u32::from_be_bytes(data[12..16].try_into().unwrap()) as usize).min(width);
                let plane = u32::from_be_bytes(data[16..20].try_into().unwrap()) as usize;
                let planes = u32::from_be_bytes(data[20..24].try_into().unwrap()) as usize;
                let row_pitch =
                    (u32::from_be_bytes(data[24..28].try_into().unwrap()) as usize).max(1);
                let col_pitch =
                    (u32::from_be_bytes(data[28..32].try_into().unwrap()) as usize).max(1);
                let degree = u32::from_be_bytes(data[32..36].try_into().unwrap()) as usize;
                if degree > 16 || data.len() < 36 + (degree + 1) * 8 {
                    continue;
                }
                let mut coeffs = Vec::with_capacity(degree + 1);
                for k in 0..=degree {
                    let off = 36 + k * 8;
                    coeffs.push(f64::from_be_bytes(data[off..off + 8].try_into().unwrap()));
                }
                let p_end = (plane + planes).min(cpp);
                if top >= bottom || left >= right || plane >= p_end {
                    continue;
                }

                buf[top * row_stride..bottom * row_stride]
                    .par_chunks_exact_mut(row_stride)
                    .enumerate()
                    .for_each(|(dr, row)| {
                        if dr % row_pitch != 0 {
                            return;
                        }
                        let mut c = left;
                        while c < right {
                            let base = c * cpp;
                            for p in plane..p_end {
                                let x = row[base + p].clamp(0.0, 1.0) as f64;
                                // Horner's method: c[0] + x*(c[1] + x*(c[2] + ...))
                                let mut acc = 0.0_f64;
                                for &ck in coeffs.iter().rev() {
                                    acc = acc * x + ck;
                                }
                                row[base + p] = acc.clamp(0.0, 1.0) as f32;
                            }
                            c += col_pitch;
                        }
                    });
            }
            // MapTable (DNG 1.3+, ID = 7)
            7 if data.len() >= 36 => {
                let top = (u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize).min(height);
                let left = (u32::from_be_bytes(data[4..8].try_into().unwrap()) as usize).min(width);
                let bottom =
                    (u32::from_be_bytes(data[8..12].try_into().unwrap()) as usize).min(height);
                let right =
                    (u32::from_be_bytes(data[12..16].try_into().unwrap()) as usize).min(width);
                let plane = u32::from_be_bytes(data[16..20].try_into().unwrap()) as usize;
                let planes = u32::from_be_bytes(data[20..24].try_into().unwrap()) as usize;
                let row_pitch =
                    (u32::from_be_bytes(data[24..28].try_into().unwrap()) as usize).max(1);
                let col_pitch =
                    (u32::from_be_bytes(data[28..32].try_into().unwrap()) as usize).max(1);
                let count_t = u32::from_be_bytes(data[32..36].try_into().unwrap()) as usize;
                if count_t == 0 || data.len() < 36 + count_t * 2 {
                    continue;
                }
                let mut lut = Vec::with_capacity(count_t);
                for k in 0..count_t {
                    let off = 36 + k * 2;
                    let v = u16::from_be_bytes([data[off], data[off + 1]]);
                    lut.push(v as f32 / 65535.0);
                }
                let max_idx = (count_t - 1) as f32;
                let p_end = (plane + planes).min(cpp);
                if top >= bottom || left >= right || plane >= p_end {
                    continue;
                }

                buf[top * row_stride..bottom * row_stride]
                    .par_chunks_exact_mut(row_stride)
                    .enumerate()
                    .for_each(|(dr, row)| {
                        if dr % row_pitch != 0 {
                            return;
                        }
                        let mut c = left;
                        while c < right {
                            let base = c * cpp;
                            for p in plane..p_end {
                                let x = row[base + p].clamp(0.0, 1.0);
                                let idx = (x * max_idx).round() as usize;
                                row[base + p] = lut[idx.min(count_t - 1)];
                            }
                            c += col_pitch;
                        }
                    });
            }
            _ => {}
        }
    }
}

/// Decodes a DNG or camera RAW file directly into scene-linear RGBA32F using `rawler`
/// (black/white rescale, DNG OpcodeList2 linearization, PPG demosaic, active-area crop,
/// as-shot white balance, color matrix calibration — staying strictly in linear light).
pub fn load_raw_linear(path: &Path) -> Result<LinearImage> {
    use rawler::imgop::develop::{Intermediate, ProcessingStep, RawDevelop};

    let meta = read_exif(path);
    let mut raw_img = rawler::decode_file(path)
        .map_err(|e| anyhow::anyhow!("Failed to decode RAW/DNG {}: {e}", path.display()))?;

    // Stage 2: Rescale to [0.0, 1.0] float and execute DNG OpcodeList2 (e.g. MapPolynomial
    // for Adobe Lossy JPEG LinearRaw DNGs) before Demosaic / WhiteBalance / Calibrate.
    raw_img
        .apply_scaling()
        .map_err(|e| anyhow::anyhow!("Failed to rescale RAW/DNG {}: {e}", path.display()))?;
    if path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("dng"))
    {
        apply_dng_opcode_list2(path, &mut raw_img);
    }

    let developer = RawDevelop {
        steps: vec![
            ProcessingStep::Demosaic,
            ProcessingStep::CropActiveArea,
            ProcessingStep::WhiteBalance,
            ProcessingStep::Calibrate,
            ProcessingStep::CropDefault,
        ],
    };

    // Guard against upstream `rawler` crop-rect assertions on newer C-RAW cameras (e.g. Canon EOS R5 Mark II):
    // if the full crop pipeline panics, cleanly fall back to Demosaic + WhiteBalance + Calibrate without crop.
    let intermediate = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        developer.develop_intermediate(&raw_img)
    })) {
        Ok(res) => res
            .map_err(|e| anyhow::anyhow!("Failed to develop RAW/DNG {}: {e}", path.display()))?,
        Err(_) => {
            let fallback_dev = RawDevelop {
                steps: vec![
                    ProcessingStep::Demosaic,
                    ProcessingStep::WhiteBalance,
                    ProcessingStep::Calibrate,
                ],
            };
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                fallback_dev.develop_intermediate(&raw_img)
            }))
            .map_err(|_| {
                anyhow::anyhow!(
                    "RAW camera model in {} is not yet supported by rawler 0.7 — convert to 16-bit TIFF or DNG first.",
                    path.display()
                )
            })?
            .map_err(|e| anyhow::anyhow!("Failed to develop RAW/DNG {}: {e}", path.display()))?
        }
    };

    let dim = intermediate.dim();
    let (w, h) = (dim.w as u32, dim.h as u32);
    let mut pixels: Vec<[f32; 4]> = match intermediate {
        Intermediate::ThreeColor(pix) => pix
            .data
            .par_iter()
            .map(|rgb| [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0), 1.0])
            .collect(),
        Intermediate::FourColor(pix) => pix
            .data
            .par_iter()
            .map(|rgba| [rgba[0].max(0.0), rgba[1].max(0.0), rgba[2].max(0.0), 1.0])
            .collect(),
        Intermediate::Monochrome(pix) => pix
            .data
            .par_iter()
            .map(|&v| {
                let c = v.max(0.0);
                [c, c, c, 1.0]
            })
            .collect(),
    };

    // Only apply neutral gray-world fallback when camera wb_coeffs metadata is genuinely missing/NaN.
    let wb_missing = raw_img.wb_coeffs[0].is_nan()
        || raw_img.wb_coeffs[1].is_nan()
        || raw_img.wb_coeffs[2].is_nan()
        || raw_img.wb_coeffs[1] <= 1e-4;

    if wb_missing {
        let mut rs = Vec::with_capacity((pixels.len() / 32).max(64));
        let mut gs = Vec::with_capacity((pixels.len() / 32).max(64));
        let mut bs = Vec::with_capacity((pixels.len() / 32).max(64));
        for p in pixels.iter().step_by(32) {
            let l = linear_luma(*p);
            if l > 1e-4 && l < 0.92 {
                rs.push(p[0]);
                gs.push(p[1]);
                bs.push(p[2]);
            }
        }
        if rs.len() >= 32 {
            rs.sort_by(|a, b| a.total_cmp(b));
            gs.sort_by(|a, b| a.total_cmp(b));
            bs.sort_by(|a, b| a.total_cmp(b));
            let mr = rs[rs.len() / 2].max(1e-5);
            let mg = gs[gs.len() / 2].max(1e-5);
            let mb = bs[bs.len() / 2].max(1e-5);
            let avg = (mr + mg + mb) / 3.0;
            let gr = (avg / mr).clamp(0.4, 2.5);
            let gg = (avg / mg).clamp(0.4, 2.5);
            let gb = (avg / mb).clamp(0.4, 2.5);
            pixels.par_iter_mut().for_each(|p| {
                p[0] *= gr;
                p[1] *= gg;
                p[2] *= gb;
            });
        }
    }

    // Highlight reconstruction: prevent magenta/pink clipped highlights when one sensor channel
    // saturates before the others by smoothly blending peaks toward neutral luminance.
    pixels.par_iter_mut().for_each(|p| {
        let max_c = p[0].max(p[1]).max(p[2]);
        let min_c = p[0].min(p[1]).min(p[2]);
        if max_c > 0.95 && min_c > 0.55 {
            let t = ((max_c - 0.95) / 0.25).clamp(0.0, 1.0);
            let neutral = max_c;
            p[0] = p[0] * (1.0 - t) + neutral * t;
            p[1] = p[1] * (1.0 - t) + neutral * t;
            p[2] = p[2] * (1.0 - t) + neutral * t;
        }
    });

    let img = LinearImage {
        width: w,
        height: h,
        pixels,
    };
    Ok(orient_linear_image(img, meta.orientation))
}

fn orient_linear_image(img: LinearImage, orientation: Option<u32>) -> LinearImage {
    let (w, h) = (img.width, img.height);
    match orientation.unwrap_or(1) {
        3 => {
            let mut out = LinearImage::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    out.set_pixel(w - 1 - x, h - 1 - y, img.pixel(x, y));
                }
            }
            out
        }
        6 => {
            // 90° CW
            let mut out = LinearImage::new(h, w);
            for y in 0..h {
                for x in 0..w {
                    out.set_pixel(h - 1 - y, x, img.pixel(x, y));
                }
            }
            out
        }
        8 => {
            // 270° CW (90° CCW)
            let mut out = LinearImage::new(h, w);
            for y in 0..h {
                for x in 0..w {
                    out.set_pixel(y, w - 1 - x, img.pixel(x, y));
                }
            }
            out
        }
        _ => img,
    }
}

/// Reads a Radiance `.hdr` (RGBE, raw or new-style RLE) file into scene-linear RGBA32F.
pub fn load_radiance_hdr(path: &Path) -> Result<LinearImage> {
    let file = File::open(path)
        .with_context(|| format!("Failed to open Radiance HDR {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    // Skip header lines until blank line
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        ensure!(n > 0, "Unexpected EOF in Radiance HDR header");
        if line.trim().is_empty() {
            break;
        }
    }
    // Parse resolution string: `-Y <H> +X <W>`
    line.clear();
    reader.read_line(&mut line)?;
    let parts: Vec<&str> = line.split_whitespace().collect();
    ensure!(parts.len() >= 4, "Invalid Radiance HDR resolution line: {line}");
    let h: u32 = parts[1].parse().context("Invalid HDR height")?;
    let w: u32 = parts[3].parse().context("Invalid HDR width")?;

    let mut pixels = vec![[0.0_f32; 4]; (w as usize) * (h as usize)];
    let mut scanline = vec![[0u8; 4]; w as usize];

    for y in 0..h as usize {
        let mut head = [0u8; 4];
        reader.read_exact(&mut head)?;
        if head[0] == 2 && head[1] == 2 && ((head[2] as usize) << 8 | head[3] as usize) == w as usize {
            // New-style adaptive RLE per channel
            for ch in 0..4 {
                let mut x = 0usize;
                while x < w as usize {
                    let mut code = [0u8; 1];
                    reader.read_exact(&mut code)?;
                    if code[0] > 128 {
                        let count = (code[0] - 128) as usize;
                        let mut val = [0u8; 1];
                        reader.read_exact(&mut val)?;
                        for k in 0..count {
                            if x + k < w as usize {
                                scanline[x + k][ch] = val[0];
                            }
                        }
                        x += count;
                    } else {
                        let count = code[0] as usize;
                        let mut buf = vec![0u8; count];
                        reader.read_exact(&mut buf)?;
                        for k in 0..count {
                            if x + k < w as usize {
                                scanline[x + k][ch] = buf[k];
                            }
                        }
                        x += count;
                    }
                }
            }
        } else {
            // Uncompressed scanline
            scanline[0] = head;
            for x in 1..w as usize {
                reader.read_exact(&mut scanline[x])?;
            }
        }

        let row_off = y * (w as usize);
        for x in 0..w as usize {
            let [r, g, b, e] = scanline[x];
            if e == 0 {
                pixels[row_off + x] = [0.0, 0.0, 0.0, 1.0];
            } else {
                let f = 2.0_f32.powi(e as i32 - 128 - 8);
                pixels[row_off + x] = [
                    (r as f32 + 0.5) * f,
                    (g as f32 + 0.5) * f,
                    (b as f32 + 0.5) * f,
                    1.0,
                ];
            }
        }
    }

    Ok(LinearImage {
        width: w,
        height: h,
        pixels,
    })
}

/// Merges exposure-bracketed linear images into a single scene-linear RGBA32F HDR image.
/// Each entry is `(linear_image, ev_scale)` where `ev_scale = shutter_s * (iso / 100.0) / f_number^2`.
pub fn merge_hdr_brackets(brackets: &[(LinearImage, f64)]) -> Result<LinearImage> {
    ensure!(!brackets.is_empty(), "No brackets provided for HDR merge");
    let (w, h) = (brackets[0].0.width, brackets[0].0.height);
    for (img, ev) in brackets {
        ensure!(
            img.width == w && img.height == h,
            "Bracket dimension mismatch: expected {w}x{h}, got {}x{}",
            img.width,
            img.height
        );
        ensure!(*ev > 0.0, "Exposure scale must be strictly positive");
    }

    if brackets.len() == 1 {
        let ev = brackets[0].1 as f32;
        let pixels = brackets[0]
            .0
            .pixels
            .par_iter()
            .map(|p| [p[0] / ev, p[1] / ev, p[2] / ev, p[3]])
            .collect();
        return Ok(LinearImage {
            width: w,
            height: h,
            pixels,
        });
    }

    // Find indices of shortest (brightest highlight recovery) and longest (deepest shadow recovery) exposures.
    let (shortest_idx, _) = brackets
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.1.total_cmp(&b.1.1))
        .unwrap();
    let (longest_idx, _) = brackets
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.1.total_cmp(&b.1.1))
        .unwrap();

    let n = (w as usize) * (h as usize);
    let pixels: Vec<[f32; 4]> = (0..n)
        .into_par_iter()
        .map(|idx| {
            let mut accum = [0.0_f64; 3];
            let mut w_sum = 0.0_f64;

            for (img, ev) in brackets {
                let p = img.pixels[idx];
                let peak = p[0].max(p[1]).max(p[2]);
                let weight = hat_certainty_weight(peak);
                if weight > 0.0 {
                    let inv_ev = 1.0 / *ev;
                    accum[0] += weight * (p[0] as f64) * inv_ev;
                    accum[1] += weight * (p[1] as f64) * inv_ev;
                    accum[2] += weight * (p[2] as f64) * inv_ev;
                    w_sum += weight;
                }
            }

            if w_sum > 1e-9 {
                [
                    (accum[0] / w_sum) as f32,
                    (accum[1] / w_sum) as f32,
                    (accum[2] / w_sum) as f32,
                    1.0,
                ]
            } else {
                // Fallback: if all clipped, use shortest exposure; if all dark, use longest exposure.
                let short_p = brackets[shortest_idx].0.pixels[idx];
                if short_p[0].max(short_p[1]).max(short_p[2]) >= 0.98 {
                    let inv_ev = (1.0 / brackets[shortest_idx].1) as f32;
                    [short_p[0] * inv_ev, short_p[1] * inv_ev, short_p[2] * inv_ev, 1.0]
                } else {
                    let long_p = brackets[longest_idx].0.pixels[idx];
                    let inv_ev = (1.0 / brackets[longest_idx].1) as f32;
                    [long_p[0] * inv_ev, long_p[1] * inv_ev, long_p[2] * inv_ev, 1.0]
                }
            }
        })
        .collect();

    Ok(LinearImage {
        width: w,
        height: h,
        pixels,
    })
}

#[inline]
fn hat_certainty_weight(z: f32) -> f64 {
    if z >= 0.98 || z <= 0.001 {
        return 0.0;
    }
    let low_ramp = ((z - 0.001) / (0.005 - 0.001)).clamp(0.0, 1.0);
    let high_ramp = ((0.98 - z) / (0.98 - 0.90)).clamp(0.0, 1.0);
    (low_ramp.min(high_ramp)) as f64
}

/// Merges exposure-bracketed images using Mertens et al. Exposure Fusion
/// (contrast × saturation × well-exposedness weights) directly into a balanced linear RGBA32F image.
pub fn merge_exposure_fusion(brackets: &[LinearImage]) -> Result<LinearImage> {
    ensure!(!brackets.is_empty(), "No brackets provided for exposure fusion");
    let (w, h) = (brackets[0].width, brackets[0].height);
    for img in brackets {
        ensure!(
            img.width == w && img.height == h,
            "Bracket dimension mismatch: expected {w}x{h}, got {}x{}",
            img.width,
            img.height
        );
    }
    if brackets.len() == 1 {
        return Ok(brackets[0].clone());
    }

    let wu = w as usize;
    let hu = h as usize;
    let n = wu * hu;

    // Compute per-bracket perceptual weights in sRGB display space (where 0.5 is mid-gray)
    let weights: Vec<Vec<f32>> = brackets
        .par_iter()
        .map(|img| {
            let srgb_pix: Vec<[f32; 3]> = img
                .pixels
                .iter()
                .map(|p| [linear_to_srgb(p[0]), linear_to_srgb(p[1]), linear_to_srgb(p[2])])
                .collect();
            let luma = |idx: usize| -> f32 {
                0.2126 * srgb_pix[idx][0] + 0.7152 * srgb_pix[idx][1] + 0.0722 * srgb_pix[idx][2]
            };
            let mut w_map = vec![0.0_f32; n];
            let inv_2s2 = 1.0 / (2.0 * 0.2_f32 * 0.2_f32);
            for y in 0..hu {
                for x in 0..wu {
                    let idx = y * wu + x;
                    let p = srgb_pix[idx];
                    let contrast = if x > 0 && y > 0 && x + 1 < wu && y + 1 < hu {
                        (4.0 * luma(idx)
                            - luma(idx - 1)
                            - luma(idx + 1)
                            - luma(idx - wu)
                            - luma(idx + wu))
                        .abs()
                    } else {
                        0.0
                    };
                    let mean = (p[0] + p[1] + p[2]) / 3.0;
                    let sat = (((p[0] - mean).powi(2)
                        + (p[1] - mean).powi(2)
                        + (p[2] - mean).powi(2))
                        / 3.0)
                        .sqrt();
                    let well = (-(p[0] - 0.5).powi(2) * inv_2s2).exp()
                        * (-(p[1] - 0.5).powi(2) * inv_2s2).exp()
                        * (-(p[2] - 0.5).powi(2) * inv_2s2).exp();
                    w_map[idx] = (contrast + 0.05) * (sat + 0.05) * (well + 1e-4);
                }
            }
            w_map
        })
        .collect();

    let pixels: Vec<[f32; 4]> = (0..n)
        .into_par_iter()
        .map(|idx| {
            let mut w_sum = 0.0_f32;
            for wm in &weights {
                w_sum += wm[idx];
            }
            if w_sum <= 1e-12 {
                return brackets[0].pixels[idx];
            }
            let inv_w = 1.0 / w_sum;
            let mut acc = [0.0_f32; 3];
            for (img, wm) in brackets.iter().zip(&weights) {
                let f = wm[idx] * inv_w;
                let p = img.pixels[idx];
                acc[0] += p[0] * f;
                acc[1] += p[1] * f;
                acc[2] += p[2] * f;
            }
            [acc[0], acc[1], acc[2], 1.0]
        })
        .collect();

    Ok(LinearImage {
        width: w,
        height: h,
        pixels,
    })
}

/// Writes a 32-bit float RGBA OpenEXR file (lossless ZIP/PIZ-compatible scanline EXR).
pub fn write_exr_rgba32f(path: &Path, img: &LinearImage) -> Result<()> {
    exr_io::write_rgba_file(
        path,
        img.width as usize,
        img.height as usize,
        |x, y| {
            let p = img.pixel(x as u32, y as u32);
            (p[0], p[1], p[2], p[3])
        },
    )
    .with_context(|| format!("Failed to write EXR {}", path.display()))
}

/// Writes a compact 16-bit half-float RGBA OpenEXR file (~1/4 the size of 32-bit EXR while
/// preserving full HDR range up to 65,504 linear radiance — ideal for VFX HDRI libraries).
pub fn write_exr_rgba16f(path: &Path, img: &LinearImage) -> Result<()> {
    use exr::prelude::f16;
    exr_io::write_rgba_file(
        path,
        img.width as usize,
        img.height as usize,
        |x, y| {
            let p = img.pixel(x as u32, y as u32);
            (
                f16::from_f32(p[0].clamp(0.0, 65504.0)),
                f16::from_f32(p[1].clamp(0.0, 65504.0)),
                f16::from_f32(p[2].clamp(0.0, 65504.0)),
                f16::from_f32(p[3].clamp(0.0, 1.0)),
            )
        },
    )
    .with_context(|| format!("Failed to write 16-bit half-float EXR {}", path.display()))
}

/// Writes an ACES Filmic tone-mapped 8-bit sRGB PNG preview.
pub fn write_tonemapped_png(path: &Path, img: &LinearImage, exposure_ev: f32) -> Result<()> {
    let gain = 2.0_f32.powf(exposure_ev);
    let mut out = RgbImage::new(img.width, img.height);

    for y in 0..img.height {
        for x in 0..img.width {
            let p = img.pixel(x, y);
            let r = (linear_to_srgb(aces_filmic(p[0] * gain)) * 255.0).round() as u8;
            let g = (linear_to_srgb(aces_filmic(p[1] * gain)) * 255.0).round() as u8;
            let b = (linear_to_srgb(aces_filmic(p[2] * gain)) * 255.0).round() as u8;
            out.put_pixel(x, y, Rgb([r, g, b]));
        }
    }

    out.save(path)
        .with_context(|| format!("Failed to write PNG {}", path.display()))
}

/// Writes a 16-bit scene-linear (gamma 1.0) TIFF file for linear VFX/compositing workflows.
pub fn write_linear_tiff16(path: &Path, img: &LinearImage, exposure_ev: f32) -> Result<()> {
    let gain = 2.0_f32.powf(exposure_ev);
    let mut raw = vec![0u16; (img.width as usize) * (img.height as usize) * 3];
    raw.par_chunks_exact_mut(3)
        .zip(img.pixels.par_iter())
        .for_each(|(dst, p)| {
            dst[0] = ((p[0] * gain).clamp(0.0, 1.0) * 65535.0).round() as u16;
            dst[1] = ((p[1] * gain).clamp(0.0, 1.0) * 65535.0).round() as u16;
            dst[2] = ((p[2] * gain).clamp(0.0, 1.0) * 65535.0).round() as u16;
        });
    let buf = image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::from_raw(img.width, img.height, raw)
        .context("Failed to create 16-bit linear TIFF buffer")?;
    buf.save(path)
        .with_context(|| format!("Failed to write 16-bit linear TIFF {}", path.display()))
}

/// Writes an ACES Filmic tone-mapped 16-bit sRGB TIFF file for print/Photoshop grading.
pub fn write_tonemapped_tiff16(path: &Path, img: &LinearImage, exposure_ev: f32) -> Result<()> {
    let gain = 2.0_f32.powf(exposure_ev);
    let mut raw = vec![0u16; (img.width as usize) * (img.height as usize) * 3];
    raw.par_chunks_exact_mut(3)
        .zip(img.pixels.par_iter())
        .for_each(|(dst, p)| {
            dst[0] = (linear_to_srgb(aces_filmic(p[0] * gain)) * 65535.0).round() as u16;
            dst[1] = (linear_to_srgb(aces_filmic(p[1] * gain)) * 65535.0).round() as u16;
            dst[2] = (linear_to_srgb(aces_filmic(p[2] * gain)) * 65535.0).round() as u16;
        });
    let buf = image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::from_raw(img.width, img.height, raw)
        .context("Failed to create 16-bit TIFF buffer")?;
    buf.save(path)
        .with_context(|| format!("Failed to write 16-bit TIFF {}", path.display()))
}

/// Writes an uncompressed Radiance `.hdr` (RGBE) scene-linear HDRI file (widely supported in Unreal/Blender/Unity).
pub fn write_radiance_hdr(path: &Path, img: &LinearImage) -> Result<()> {
    use std::io::{BufWriter, Write};
    let file = File::create(path)
        .with_context(|| format!("Failed to create Radiance HDR {}", path.display()))?;
    let mut w = BufWriter::new(file);
    writeln!(w, "#?RADIANCE")?;
    writeln!(w, "SOFTWARE=RustORamaGUI (Carbon)")?;
    writeln!(w, "FORMAT=32-bit_rle_rgbe")?;
    writeln!(w)?;
    writeln!(w, "-Y {} +X {}", img.height, img.width)?;

    let mut row_bytes = Vec::with_capacity((img.width as usize) * 4);
    for y in 0..img.height {
        row_bytes.clear();
        for x in 0..img.width {
            let p = img.pixel(x, y);
            let (r, g, b) = (p[0].max(0.0), p[1].max(0.0), p[2].max(0.0));
            let v = r.max(g).max(b);
            if v < 1e-32 {
                row_bytes.extend_from_slice(&[0, 0, 0, 0]);
            } else {
                let exp = v.log2().floor() as i32 + 1;
                let scale = 2.0_f32.powi(-exp) * 256.0;
                let rb = (r * scale).clamp(0.0, 255.0) as u8;
                let gb = (g * scale).clamp(0.0, 255.0) as u8;
                let bb = (b * scale).clamp(0.0, 255.0) as u8;
                let eb = (exp + 128).clamp(0, 255) as u8;
                row_bytes.extend_from_slice(&[rb, gb, bb, eb]);
            }
        }
        w.write_all(&row_bytes)?;
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_srgb_linear_roundtrip() {
        for i in 0..=255 {
            let s = i as f32 / 255.0;
            let lin = srgb_to_linear(s);
            let back = linear_to_srgb(lin);
            assert!((s - back).abs() < 1e-5, "s={s}, back={back}");
        }
    }

    #[test]
    fn test_exr_roundtrip_and_tonemapped_png() {
        let mut img = LinearImage::new(32, 16);
        for y in 0..16 {
            for x in 0..32 {
                img.set_pixel(x, y, [x as f32 * 0.5, y as f32 * 2.0, 0.25, 1.0]);
            }
        }
        let tmp = std::env::temp_dir();
        let exr_path = tmp.join("carbon_test_roundtrip.exr");
        let png_path = tmp.join("carbon_test_preview.png");

        write_exr_rgba32f(&exr_path, &img).unwrap();
        let loaded = load_linear_image(&exr_path).unwrap();
        assert_eq!(loaded.width, 32);
        assert_eq!(loaded.height, 16);
        let p = loaded.pixel(20, 10);
        assert!((p[0] - 10.0).abs() < 1e-5);
        assert!((p[1] - 20.0).abs() < 1e-5);

        write_tonemapped_png(&png_path, &loaded, 0.0).unwrap();
        assert!(png_path.exists());

        let _ = std::fs::remove_file(&exr_path);
        let _ = std::fs::remove_file(&png_path);
    }

    #[test]
    fn test_hdr_bracket_merge_recovers_dynamic_range() {
        // True scene radiance: dark shadow = 0.02, midtone = 0.5, bright highlight = 10.0
        let truth = [
            [0.02_f32, 0.02, 0.02],
            [0.5_f32, 0.5, 0.5],
            [10.0_f32, 10.0, 10.0],
        ];
        let exposures = [0.05_f64, 0.5, 4.0];
        let brackets: Vec<(LinearImage, f64)> = exposures
            .iter()
            .map(|&ev| {
                let mut img = LinearImage::new(3, 1);
                for (x, t) in truth.iter().enumerate() {
                    let s = ev as f32;
                    img.set_pixel(
                        x as u32,
                        0,
                        [
                            (t[0] * s).min(1.0),
                            (t[1] * s).min(1.0),
                            (t[2] * s).min(1.0),
                            1.0,
                        ],
                    );
                }
                (img, ev)
            })
            .collect();

        let merged = merge_hdr_brackets(&brackets).unwrap();
        for (x, t) in truth.iter().enumerate() {
            let p = merged.pixel(x as u32, 0);
            assert!(
                (p[0] - t[0]).abs() < 1e-3,
                "x={x}: expected {}, got {}",
                t[0],
                p[0]
            );
        }
    }

    #[test]
    fn test_exposure_fusion_and_hdr_tiff_exports() {
        let dark = LinearImage {
            width: 8,
            height: 8,
            pixels: vec![[0.01, 0.01, 0.01, 1.0]; 64],
        };
        let mid = LinearImage {
            width: 8,
            height: 8,
            pixels: vec![[0.214, 0.214, 0.214, 1.0]; 64], // ~0.5 sRGB
        };
        let bright = LinearImage {
            width: 8,
            height: 8,
            pixels: vec![[0.98, 0.98, 0.98, 1.0]; 64],
        };
        let fused = merge_exposure_fusion(&[dark, mid, bright]).unwrap();
        assert!((fused.pixel(4, 4)[0] - 0.214).abs() < 0.05);

        let tmp = std::env::temp_dir();
        let hdr_path = tmp.join("carbon_test.hdr");
        let tif_path = tmp.join("carbon_test_16.tif");
        let psd_path = tmp.join("carbon_test_layered.psd");
        write_radiance_hdr(&hdr_path, &fused).unwrap();
        let hdr_back = load_linear_image(&hdr_path).unwrap();
        assert_eq!(hdr_back.width, 8);
        assert!((hdr_back.pixel(4, 4)[0] - fused.pixel(4, 4)[0]).abs() < 0.02);

        write_tonemapped_tiff16(&tif_path, &fused, 0.0).unwrap();
        psd::write_layered_psd(
            &psd_path,
            &fused,
            &[psd::PsdLayerInput {
                name: "view_0".to_string(),
                image: &fused,
            }],
            0.0,
        )
        .unwrap();
        let psd_bytes = std::fs::read(&psd_path).unwrap();
        assert_eq!(&psd_bytes[0..4], b"8BPS");
        assert!(hdr_path.exists() && tif_path.exists());
        let _ = std::fs::remove_file(&hdr_path);
        let _ = std::fs::remove_file(&tif_path);
        let _ = std::fs::remove_file(&psd_path);
    }
}
