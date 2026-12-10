//! Photographic camera RAW/DNG denoiser for 32-bit scene-linear HDR source frames.
//!
//! Uses a Generalized Anscombe Variance-Stabilizing Transform + Rec.709 YCbCr luminance-guided
//! bilateral chroma filter + detail-preserving bilateral luminance filter + unbiased Makitalo-Foi
//! inverse Anscombe back to 32-bit linear RGB.

use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::LinearImage;

/// Photographic camera RAW/DNG denoiser in 32-bit scene-linear light (uniform luma & chroma strength).
pub fn denoise_photographic_linear(img: &mut LinearImage, strength: f32) -> f32 {
    denoise_photographic_linear_split(img, strength, strength * 1.15, None)
}

/// Photographic camera RAW/DNG denoiser in 32-bit scene-linear light with independent
/// `luma_strength` and `chroma_strength` controls and optional cooperative cancellation:
/// 1. Generalized Anscombe Variance-Stabilizing Transform (converts Poisson photon shot noise -> Gaussian)
/// 2. Rec.709 YCbCr separation
/// 3. Aggressive luminance-guided bilateral chroma filter (eliminates high-ISO magenta/green blotches
///    without bleeding across luminance edges)
/// 4. Detail-preserving bilateral luminance filter (removes fine sensor grain while preserving clouds & edges)
/// 5. Exact unbiased Inverse Anscombe + Rec.709 -> linear RGB
///
/// Returns the measured linear RMS noise delta so callers can report denoising strength.
pub fn denoise_photographic_linear_split(
    img: &mut LinearImage,
    luma_strength: f32,
    chroma_strength: f32,
    cancel: Option<&AtomicBool>,
) -> f32 {
    let w = img.width as usize;
    let h = img.height as usize;
    let n = w * h;
    if w < 8 || h < 8 || img.pixels.len() < n {
        return 0.0;
    }
    let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    if is_cancelled() {
        return 0.0;
    }

    let luma_s = luma_strength.clamp(0.0, 2.5);
    let chroma_s = chroma_strength.clamp(0.0, 2.5);
    if luma_s < 1e-3 && chroma_s < 1e-3 {
        return 0.0;
    }

    // Estimate median luminance to adapt Anscombe gain cleanly to dark/bright linear RAWs
    let mut lumas: Vec<f32> = img
        .pixels
        .iter()
        .step_by(32)
        .map(|p| (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0))
        .filter(|&l| l > 1e-5)
        .collect();
    let med = if lumas.len() >= 16 {
        lumas.sort_by(|a, b| a.total_cmp(b));
        lumas[lumas.len() / 2].max(1e-4)
    } else {
        0.18
    };
    let anscombe_gain = (24.0 / med).clamp(20.0, 600.0);
    let inv_gain = 1.0 / anscombe_gain;

    // 1. Forward Generalized Anscombe + Rec.709 YCbCr conversion in parallel
    let mut y_buf = vec![0.0_f32; n];
    let mut cb_buf = vec![0.0_f32; n];
    let mut cr_buf = vec![0.0_f32; n];
    y_buf
        .par_iter_mut()
        .zip(cb_buf.par_iter_mut())
        .zip(cr_buf.par_iter_mut())
        .zip(img.pixels.par_iter())
        .for_each(|(((yo, cbo), cro), p)| {
            let ar = 2.0 * (p[0].max(0.0) * anscombe_gain + 0.375).sqrt();
            let ag = 2.0 * (p[1].max(0.0) * anscombe_gain + 0.375).sqrt();
            let ab = 2.0 * (p[2].max(0.0) * anscombe_gain + 0.375).sqrt();
            let y = 0.2126 * ar + 0.7152 * ag + 0.0722 * ab;
            *yo = y;
            *cbo = ab - y;
            *cro = ar - y;
        });

    // 2. Estimate noise std sigma_y via fast MAD of horizontal Laplacian on Y (robust against edges)
    let mut diffs: Vec<f32> = Vec::with_capacity(n / 16);
    for row in (1..(h - 1)).step_by(4) {
        let base = row * w;
        for col in (1..(w - 1)).step_by(4) {
            let lap =
                (2.0 * y_buf[base + col] - y_buf[base + col - 1] - y_buf[base + col + 1]).abs();
            diffs.push(lap);
        }
    }
    let sigma_y = if diffs.len() >= 32 {
        diffs.sort_by(|a, b| a.total_cmp(b));
        // MAD of 1D Laplacian [ -1, 2, -1 ] has std = sqrt(6) * sigma -> sigma ≈ MAD / (0.6745 * 2.4495)
        (diffs[diffs.len() / 2] / 1.652).clamp(0.15, 3.0)
    } else {
        0.65
    };

    // 3. Aggressive Luminance-Guided Bilateral Filter on Chroma (Cb, Cr) — kills magenta/green blotches
    let mut cb_out = cb_buf.clone();
    let mut cr_out = cr_buf.clone();
    if chroma_s >= 1e-3 && !is_cancelled() {
        let inv_2sy_chroma = 1.0 / (2.0 * (sigma_y * 2.4 * chroma_s).powi(2));
        let inv_2sp_chroma = 1.0 / (2.0 * 4.5_f32.powi(2));
        let offsets_chroma: [isize; 7] = [-6, -4, -2, 0, 2, 4, 6];

        cb_out
            .par_chunks_exact_mut(w)
            .zip(cr_out.par_chunks_exact_mut(w))
            .enumerate()
            .for_each(|(py, (cb_row, cr_row))| {
                if is_cancelled() {
                    return;
                }
                let row_base = py * w;
                for px in 0..w {
                    let yc = y_buf[row_base + px];
                    let mut sum_cb = 0.0_f32;
                    let mut sum_cr = 0.0_f32;
                    let mut w_sum = 0.0_f32;
                    for &dy in &offsets_chroma {
                        let ny = (py as isize + dy).clamp(0, h as isize - 1) as usize;
                        let nbase = ny * w;
                        let dy2 = (dy * dy) as f32;
                        for &dx in &offsets_chroma {
                            let nx = (px as isize + dx).clamp(0, w as isize - 1) as usize;
                            let nidx = nbase + nx;
                            let d_y = y_buf[nidx] - yc;
                            let wt = (-(dy2 + (dx * dx) as f32) * inv_2sp_chroma
                                - (d_y * d_y) * inv_2sy_chroma)
                                .exp();
                            sum_cb += cb_buf[nidx] * wt;
                            sum_cr += cr_buf[nidx] * wt;
                            w_sum += wt;
                        }
                    }
                    let inv = 1.0 / w_sum.max(1e-6);
                    cb_row[px] = sum_cb * inv;
                    cr_row[px] = sum_cr * inv;
                }
            });
    }

    if is_cancelled() {
        return 0.0;
    }

    // 4. Detail-preserving Bilateral Filter on Luminance (Y)
    let mut y_out = y_buf.clone();
    if luma_s >= 1e-3 && !is_cancelled() {
        let inv_2sy_luma = 1.0 / (2.0 * (sigma_y * 1.45 * luma_s).powi(2));
        let inv_2sp_luma = 1.0 / (2.0 * 2.2_f32.powi(2));

        y_out
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(py, y_row)| {
                if is_cancelled() {
                    return;
                }
                let row_base = py * w;
                for px in 0..w {
                    let yc = y_buf[row_base + px];
                    let mut sum_y = 0.0_f32;
                    let mut w_sum = 0.0_f32;
                    for dy in -3isize..=3 {
                        let ny = (py as isize + dy).clamp(0, h as isize - 1) as usize;
                        let nbase = ny * w;
                        let dy2 = (dy * dy) as f32;
                        for dx in -3isize..=3 {
                            let nx = (px as isize + dx).clamp(0, w as isize - 1) as usize;
                            let yn = y_buf[nbase + nx];
                            let d_y = yn - yc;
                            let wt = (-(dy2 + (dx * dx) as f32) * inv_2sp_luma
                                - (d_y * d_y) * inv_2sy_luma)
                                .exp();
                            sum_y += yn * wt;
                            w_sum += wt;
                        }
                    }
                    y_row[px] = sum_y / w_sum.max(1e-6);
                }
            });
    }

    if is_cancelled() {
        return 0.0;
    }

    // 5. Rec.709 YCbCr -> Anscombe RGB -> Unbiased Inverse Anscombe -> Linear RGB
    let inv_anscombe = |a: f32| -> f32 {
        let a = a.max(0.0);
        // Makitalo-Foi unbiased algebraic inverse for Generalized Anscombe
        let v = (0.25 * a * a - 0.125).max(0.0);
        v * inv_gain
    };

    let diff_sq: f64 = img
        .pixels
        .par_iter_mut()
        .enumerate()
        .map(|(i, p)| {
            let y = y_out[i];
            let cb = cb_out[i];
            let cr = cr_out[i];
            let ar = y + cr;
            let ab = y + cb;
            let ag = (y - 0.2126 * ar - 0.0722 * ab) / 0.7152;
            let nr = inv_anscombe(ar);
            let ng = inv_anscombe(ag);
            let nb = inv_anscombe(ab);
            let d = ((nr - p[0]) as f64).powi(2)
                + ((ng - p[1]) as f64).powi(2)
                + ((nb - p[2]) as f64).powi(2);
            p[0] = nr;
            p[1] = ng;
            p[2] = nb;
            d
        })
        .sum();

    (diff_sq / (n.max(1) * 3) as f64).sqrt() as f32
}
