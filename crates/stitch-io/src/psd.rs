//! Layered Adobe Photoshop (`.psd`) 8-bit RGBA exporter with composite + per-view layers.

use crate::{LinearImage, aces_filmic, linear_to_srgb};
use anyhow::{Context, Result, ensure};
use std::io::Write;
use std::path::Path;

/// One named panorama layer (scene-linear RGBA32F, alpha > 0.5 = valid coverage).
pub struct PsdLayerInput<'a> {
    pub name: String,
    pub image: &'a LinearImage,
}

struct BinBuf(Vec<u8>);

impl BinBuf {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_be_bytes());
    }
    fn i16(&mut self, v: i16) {
        self.0.extend_from_slice(&v.to_be_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_be_bytes());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.0.extend_from_slice(b);
    }
    fn pad_even(&mut self) {
        if self.0.len() % 2 != 0 {
            self.0.push(0);
        }
    }
    fn pad4(&mut self) {
        while self.0.len() % 4 != 0 {
            self.0.push(0);
        }
    }
}

#[inline]
fn tonemap_u8(v: f32, gain: f32) -> u8 {
    (linear_to_srgb(aces_filmic(v * gain)) * 255.0).round() as u8
}

/// Writes a layered 8-bit RGBA Photoshop `.psd` file containing the blended `composite`
/// plus each individual warped view in `layers` (with alpha mask).
pub fn write_layered_psd(
    path: &Path,
    composite: &LinearImage,
    layers: &[PsdLayerInput<'_>],
    exposure_ev: f32,
) -> Result<()> {
    let w = composite.width;
    let h = composite.height;
    ensure!(w > 0 && h > 0 && w <= 30_000 && h <= 30_000, "PSD dimensions must be in 1..=30000");
    let gain = 2.0_f32.powf(exposure_ev);
    let plane_len = (w as usize) * (h as usize);

    // 1. File Header (26 bytes)
    let mut out = BinBuf::new();
    out.bytes(b"8BPS");
    out.u16(1); // Version 1 (PSD)
    out.bytes(&[0; 6]);
    out.u16(4); // 4 channels: R, G, B, A
    out.u32(h);
    out.u32(w);
    out.u16(8); // 8 bits per channel
    out.u16(3); // RGB color mode

    // 2. Color Mode Data + Image Resources (empty)
    out.u32(0);
    out.u32(0);

    // 3. Layer and Mask Information Section
    let mut layer_info = BinBuf::new();
    layer_info.i16(layers.len() as i16);

    let mut ch_data = BinBuf::new();
    for layer in layers {
        ensure!(
            layer.image.width == w && layer.image.height == h,
            "PSD layer '{}' dimensions mismatch",
            layer.name
        );
        // Layer rectangle: top, left, bottom, right
        layer_info.u32(0);
        layer_info.u32(0);
        layer_info.u32(h);
        layer_info.u32(w);
        layer_info.u16(4); // R, G, B, A

        let ch_bytes = (2 + plane_len) as u32;
        for ch_id in [0i16, 1, 2, -1] {
            layer_info.i16(ch_id);
            layer_info.u32(ch_bytes);
        }

        layer_info.bytes(b"8BIM");
        layer_info.bytes(b"norm");
        layer_info.u8(255); // opacity
        layer_info.u8(0); // clipping
        layer_info.u8(0); // flags (visible)
        layer_info.u8(0); // filler

        // Extra data: mask(0) + blending ranges(0) + pascal name padded to 4 bytes
        let mut extra = BinBuf::new();
        extra.u32(0);
        extra.u32(0);
        let name_bytes = layer.name.as_bytes();
        let name_len = name_bytes.len().min(255);
        extra.u8(name_len as u8);
        extra.bytes(&name_bytes[..name_len]);
        extra.pad4();

        layer_info.u32(extra.0.len() as u32);
        layer_info.bytes(&extra.0);

        // Append uncompressed channel planes: R, G, B, A
        for ch in 0..4 {
            ch_data.u16(0); // raw uncompressed
            for p in &layer.image.pixels {
                let b = if ch < 3 {
                    tonemap_u8(p[ch], gain)
                } else {
                    (p[3].clamp(0.0, 1.0) * 255.0).round() as u8
                };
                ch_data.u8(b);
            }
        }
    }

    layer_info.bytes(&ch_data.0);
    layer_info.pad_even();

    let mut lm_section = BinBuf::new();
    if layers.is_empty() {
        lm_section.u32(0);
        lm_section.u32(0);
    } else {
        lm_section.u32(layer_info.0.len() as u32);
        lm_section.bytes(&layer_info.0);
        lm_section.u32(0); // global layer mask info
    }

    out.u32(lm_section.0.len() as u32);
    out.bytes(&lm_section.0);

    // 4. Merged Image Data (uncompressed planar R, G, B, A)
    out.u16(0);
    for ch in 0..4 {
        for p in &composite.pixels {
            let b = if ch < 3 {
                tonemap_u8(p[ch], gain)
            } else {
                (p[3].clamp(0.0, 1.0) * 255.0).round() as u8
            };
            out.u8(b);
        }
    }

    let mut file = std::fs::File::create(path)
        .with_context(|| format!("Failed to create PSD {}", path.display()))?;
    file.write_all(&out.0)?;
    Ok(())
}
