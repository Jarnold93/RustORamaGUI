//! 32-bit Scene-Linear Focus Stacking with Focus-Breathing Alignment & Multi-Band Laplacian Pyramid Fusion.
//!
//! Aligns a stack of frames shot at different focus distances (compensating for translation and
//! isotropic scale / focus breathing), computes local Modified Laplacian sharpness energy, and
//! fuses the sharpest in-focus regions across a 6-level Laplacian pyramid with anti-ringing
//! envelope clamping so zero halos appear around high-contrast focus transitions.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::LinearImage;

/// Result of a multi-frame 32-bit scene-linear Focus Stack merge.
#[derive(Debug, Clone)]
pub struct FocusStackResult {
    /// Front-to-back sharp 32-bit scene-linear merged image.
    pub image: LinearImage,
    /// Per-pixel winning source frame index (`0..num_frames`), useful for visual Focus Depth Maps.
    pub depth_map: Vec<u8>,
    /// Measured alignment transforms `(scale, dx_px, dy_px)` applied to each input frame relative to reference.
    pub alignments: Vec<(f32, f32, f32)>,
}

/// Computes a fast luminance buffer (downsampled by `stride`) for coarse-to-fine focus-breathing alignment.
fn luminance_buffer(img: &LinearImage) -> Vec<f32> {
    img.pixels
        .par_iter()
        .map(|p| (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0).sqrt())
        .collect()
}

fn downsample_2x(src: &[f32], w: usize, h: usize) -> (usize, usize, Vec<f32>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0.0_f32; nw * nh];
    dst.par_chunks_exact_mut(nw)
        .enumerate()
        .for_each(|(y, row)| {
            let sy0 = (y * 2).min(h - 1) * w;
            let sy1 = (y * 2 + 1).min(h - 1) * w;
            for x in 0..nw {
                let sx0 = (x * 2).min(w - 1);
                let sx1 = (x * 2 + 1).min(w - 1);
                row[x] = 0.25 * (src[sy0 + sx0] + src[sy0 + sx1] + src[sy1 + sx0] + src[sy1 + sx1]);
            }
        });
    (nw, nh, dst)
}

#[inline]
fn sample_bilinear_f32(buf: &[f32], w: usize, h: usize, fx: f32, fy: f32) -> f32 {
    let x0 = (fx.floor() as isize).clamp(0, w as isize - 1) as usize;
    let y0 = (fy.floor() as isize).clamp(0, h as isize - 1) as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = (fx - fx.floor()).clamp(0.0, 1.0);
    let ty = (fy - fy.floor()).clamp(0.0, 1.0);
    let a = buf[y0 * w + x0] * (1.0 - tx) + buf[y0 * w + x1] * tx;
    let b = buf[y1 * w + x0] * (1.0 - tx) + buf[y1 * w + x1] * tx;
    a * (1.0 - ty) + b * ty
}

#[inline]
fn sample_bilinear_rgba(img: &LinearImage, fx: f32, fy: f32) -> [f32; 4] {
    let w = img.width as usize;
    let h = img.height as usize;
    if fx < 0.0 || fy < 0.0 || fx > (w - 1) as f32 || fy > (h - 1) as f32 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let x0 = (fx.floor() as usize).min(w - 1);
    let y0 = (fy.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - fx.floor();
    let ty = fy - fy.floor();
    let p00 = img.pixels[y0 * w + x0];
    let p10 = img.pixels[y0 * w + x1];
    let p01 = img.pixels[y1 * w + x0];
    let p11 = img.pixels[y1 * w + x1];
    let mut out = [0.0_f32; 4];
    for c in 0..4 {
        let top = p00[c] * (1.0 - tx) + p10[c] * tx;
        let bot = p01[c] * (1.0 - tx) + p11[c] * tx;
        out[c] = top * (1.0 - ty) + bot * ty;
    }
    out
}

/// Estimates isotropic focus-breathing scale `s` and sub-pixel translation `(dx, dy)`
/// mapping reference pixel `(x, y)` to source pixel `c + s * (p - c) + (dx, dy)`
/// using a 3-level coarse-to-fine Gauss-Newton / coordinate refinement on luminance.
fn estimate_focus_breathing_transform(
    ref_lum: &[f32],
    src_lum: &[f32],
    w: usize,
    h: usize,
) -> (f32, f32, f32) {
    // Build 3-level pyramid (1/1, 1/2, 1/4) for fast robust alignment even with heavy bokeh
    let (w2, h2, r2) = downsample_2x(ref_lum, w, h);
    let (_, _, s2) = downsample_2x(src_lum, w, h);
    let (w4, h4, r4) = downsample_2x(&r2, w2, h2);
    let (_, _, s4) = downsample_2x(&s2, w2, h2);

    let levels: [(&[f32], &[f32], usize, usize, f32); 3] = [
        (&r4, &s4, w4, h4, 0.25),
        (&r2, &s2, w2, h2, 0.50),
        (ref_lum, src_lum, w, h, 1.0),
    ];

    let mut scale = 1.0_f32;
    let mut dx = 0.0_f32; // in full-res pixels
    let mut dy = 0.0_f32;

    for &(rl, sl, lw, lh, lscale) in &levels {
        if lw < 16 || lh < 16 {
            continue;
        }
        let cx = lw as f32 * 0.5;
        let cy = lh as f32 * 0.5;
        let margin_x = (lw / 12).max(4);
        let margin_y = (lh / 12).max(4);
        let step = ((lw.max(lh)) / 96).max(1);

        let eval_cost = |sc: f32, dxf: f32, dyf: f32| -> f32 {
            let ldx = dxf * lscale;
            let ldy = dyf * lscale;
            let mut sum = 0.0_f32;
            let mut cnt = 0.0_f32;
            let mut y = margin_y;
            while y < lh - margin_y {
                let fy = y as f32;
                let row = y * lw;
                let mut x = margin_x;
                while x < lw - margin_x {
                    let fx = x as f32;
                    let sx = cx + (fx - cx) * sc + ldx;
                    let sy = cy + (fy - cy) * sc + ldy;
                    let diff = (rl[row + x] - sample_bilinear_f32(sl, lw, lh, sx, sy)).abs();
                    sum += diff;
                    cnt += 1.0;
                    x += step;
                }
                y += step;
            }
            if cnt > 0.0 { sum / cnt } else { f32::INFINITY }
        };

        let mut best_cost = eval_cost(scale, dx, dy);
        let mut step_t = if lscale < 0.3 { 4.0_f32 } else if lscale < 0.6 { 1.5 } else { 0.5 };
        let mut step_s = if lscale < 0.3 { 0.012_f32 } else if lscale < 0.6 { 0.004 } else { 0.0012 };

        for _ in 0..5 {
            let mut improved = false;
            for &(ds, ddx, ddy) in &[
                (0.0, step_t, 0.0),
                (0.0, -step_t, 0.0),
                (0.0, 0.0, step_t),
                (0.0, 0.0, -step_t),
                (step_s, 0.0, 0.0),
                (-step_s, 0.0, 0.0),
            ] {
                let ns = (scale + ds).clamp(0.92, 1.08);
                let nx = (dx + ddx).clamp(-(w as f32 * 0.06), w as f32 * 0.06);
                let ny = (dy + ddy).clamp(-(h as f32 * 0.06), h as f32 * 0.06);
                let c = eval_cost(ns, nx, ny);
                if c + 1e-6 < best_cost {
                    best_cost = c;
                    scale = ns;
                    dx = nx;
                    dy = ny;
                    improved = true;
                }
            }
            if !improved {
                step_t *= 0.5;
                step_s *= 0.5;
            }
        }
    }

    (scale, dx, dy)
}

/// Warps `src` into exact alignment with the reference frame using `(scale, dx, dy)`.
fn warp_focus_frame(src: &LinearImage, scale: f32, dx: f32, dy: f32) -> LinearImage {
    if (scale - 1.0).abs() < 1e-4 && dx.abs() < 0.05 && dy.abs() < 0.05 {
        return src.clone();
    }
    let w = src.width as usize;
    let h = src.height as usize;
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let mut pixels = vec![[0.0_f32; 4]; w * h];
    pixels
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let sy = cy + (y as f32 - cy) * scale + dy;
            for (x, dst) in row.iter_mut().enumerate() {
                let sx = cx + (x as f32 - cx) * scale + dx;
                let p = sample_bilinear_rgba(src, sx, sy);
                if p[3] > 0.5 {
                    *dst = p;
                } else {
                    // Clamp edge pixels cleanly so border never turns black on slight scale shifts
                    let csx = sx.clamp(0.0, (w - 1) as f32);
                    let csy = sy.clamp(0.0, (h - 1) as f32);
                    *dst = sample_bilinear_rgba(src, csx, csy);
                }
            }
        });
    LinearImage {
        width: src.width,
        height: src.height,
        pixels,
    }
}

/// Computes local Modified Laplacian sharpness energy `|d2I/dx2| + |d2I/dy2|` smoothed over a 5×5 window
/// so high-frequency focus detail dominates while sensor noise is suppressed.
fn compute_focus_sharpness_map(img: &LinearImage) -> Vec<f32> {
    let w = img.width as usize;
    let h = img.height as usize;
    let lum: Vec<f32> = img
        .pixels
        .par_iter()
        .map(|p| (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0).sqrt())
        .collect();

    // Modified Laplacian (Nayar & Nakagawa 1994 — gold standard for focus stacking!)
    let mut ml = vec![0.0_f32; w * h];
    ml.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let ym = y.saturating_sub(1) * w;
            let y0 = y * w;
            let yp = (y + 1).min(h - 1) * w;
            for x in 0..w {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);
                let c = lum[y0 + x];
                let dxx = (2.0 * c - lum[y0 + xm] - lum[y0 + xp]).abs();
                let dyy = (2.0 * c - lum[ym + x] - lum[yp + x]).abs();
                row[x] = dxx + dyy;
            }
        });

    // Separable 5-tap Gaussian local energy smoothing (radius 2)
    let mut tmp = vec![0.0_f32; w * h];
    let k = [0.1_f32, 0.22, 0.36, 0.22, 0.1];
    tmp.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let base = y * w;
            for x in 0..w {
                let mut s = 0.0_f32;
                for (ki, &kw) in k.iter().enumerate() {
                    let sx = (x as isize + ki as isize - 2).clamp(0, w as isize - 1) as usize;
                    s += ml[base + sx] * kw;
                }
                row[x] = s;
            }
        });

    let mut out = vec![0.0_f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..w {
                let mut s = 0.0_f32;
                for (ki, &kw) in k.iter().enumerate() {
                    let sy = (y as isize + ki as isize - 2).clamp(0, h as isize - 1) as usize;
                    s += tmp[sy * w + x] * kw;
                }
                row[x] = s;
            }
        });
    out
}

fn downsample_rgba_2x(src: &[[f32; 3]], w: usize, h: usize) -> (usize, usize, Vec<[f32; 3]>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![[0.0_f32; 3]; nw * nh];
    dst.par_chunks_exact_mut(nw)
        .enumerate()
        .for_each(|(y, row)| {
            let sy0 = (y * 2).min(h - 1) * w;
            let sy1 = (y * 2 + 1).min(h - 1) * w;
            for x in 0..nw {
                let sx0 = (x * 2).min(w - 1);
                let sx1 = (x * 2 + 1).min(w - 1);
                let a = src[sy0 + sx0];
                let b = src[sy0 + sx1];
                let c = src[sy1 + sx0];
                let d = src[sy1 + sx1];
                row[x] = [
                    0.25 * (a[0] + b[0] + c[0] + d[0]),
                    0.25 * (a[1] + b[1] + c[1] + d[1]),
                    0.25 * (a[2] + b[2] + c[2] + d[2]),
                ];
            }
        });
    (nw, nh, dst)
}

fn upsample_rgba(src: &[[f32; 3]], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<[f32; 3]> {
    let mut dst = vec![[0.0_f32; 3]; dw * dh];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    dst.par_chunks_exact_mut(dw)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let ty = fy - y0 as f32;
            for (x, p) in row.iter_mut().enumerate() {
                let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let tx = fx - x0 as f32;
                let p00 = src[y0 * sw + x0];
                let p10 = src[y0 * sw + x1];
                let p01 = src[y1 * sw + x0];
                let p11 = src[y1 * sw + x1];
                for c in 0..3 {
                    let top = p00[c] * (1.0 - tx) + p10[c] * tx;
                    let bot = p01[c] * (1.0 - tx) + p11[c] * tx;
                    p[c] = top * (1.0 - ty) + bot * ty;
                }
            }
        });
    dst
}

/// Aligns (focus-breathing + translation) and merges a stack of 32-bit scene-linear frames
/// shot at different focus distances into a single front-to-back sharp 32-bit `LinearImage`
/// using a halo-free 6-level Multi-Band Laplacian Pyramid Focus Fusion.
pub fn merge_focus_stack_linear(
    frames: &[LinearImage],
    mut on_progress: impl FnMut(f32, &str),
) -> Result<FocusStackResult> {
    ensure!(!frames.is_empty(), "Focus stack requires at least 1 frame");
    let w = frames[0].width as usize;
    let h = frames[0].height as usize;
    ensure!(w >= 8 && h >= 8, "Focus stack frames too small");
    for f in frames {
        ensure!(
            f.width as usize == w && f.height as usize == h,
            "All focus stack frames must share identical dimensions ({w}x{h})"
        );
    }

    if frames.len() == 1 {
        return Ok(FocusStackResult {
            image: frames[0].clone(),
            depth_map: vec![0u8; w * h],
            alignments: vec![(1.0, 0.0, 0.0)],
        });
    }

    let n_frames = frames.len();
    let ref_idx = n_frames / 2;
    let ref_lum = luminance_buffer(&frames[ref_idx]);

    // 1. Align every frame to the middle reference frame (compensates for focus breathing & tripod shift)
    let mut aligned: Vec<LinearImage> = Vec::with_capacity(n_frames);
    let mut alignments: Vec<(f32, f32, f32)> = Vec::with_capacity(n_frames);
    for (i, frame) in frames.iter().enumerate() {
        on_progress(
            0.05 + 0.30 * (i as f32 / n_frames as f32),
            &format!("Aligning focus-breathing frame {}/{n_frames}...", i + 1),
        );
        if i == ref_idx {
            aligned.push(frame.clone());
            alignments.push((1.0, 0.0, 0.0));
        } else {
            let src_lum = luminance_buffer(frame);
            let (sc, dx, dy) = estimate_focus_breathing_transform(&ref_lum, &src_lum, w, h);
            aligned.push(warp_focus_frame(frame, sc, dx, dy));
            alignments.push((sc, dx, dy));
        }
    }

    // 2. Compute Modified Laplacian sharpness maps & crisp winner-take-all + softmax focus weights
    on_progress(0.40, "Computing Modified Laplacian sharpness energy maps...");
    let sharp_maps: Vec<Vec<f32>> = aligned
        .par_iter()
        .map(compute_focus_sharpness_map)
        .collect();

    let n_px = w * h;
    let mut depth_map = vec![0u8; n_px];
    let mut weights: Vec<Vec<f32>> = vec![vec![0.0_f32; n_px]; n_frames];

    // Winner-dominated soft sharpness weights (sharpness^4 kills out-of-focus bleed cleanly)
    let winners_and_ws: Vec<(u8, Vec<f32>)> = (0..n_px)
        .into_par_iter()
        .map(|idx| {
            let mut best_i = 0usize;
            let mut best_s = -1.0_f32;
            for k in 0..n_frames {
                let s = sharp_maps[k][idx];
                if s > best_s {
                    best_s = s;
                    best_i = k;
                }
            }
            let norm = best_s.max(1e-6);
            let mut ws = vec![0.0_f32; n_frames];
            let mut sum = 0.0_f32;
            for k in 0..n_frames {
                let r = (sharp_maps[k][idx] / norm).clamp(0.0, 1.0);
                // High exponent keeps sharp frame dominant while allowing smooth pyramid seams
                let wt = r.powi(6);
                ws[k] = wt;
                sum += wt;
            }
            let inv = 1.0 / sum.max(1e-6);
            for wt in &mut ws {
                *wt *= inv;
            }
            (best_i.min(255) as u8, ws)
        })
        .collect();

    for (idx, (win, ws)) in winners_and_ws.into_iter().enumerate() {
        depth_map[idx] = win;
        for k in 0..n_frames {
            weights[k][idx] = ws[k];
        }
    }

    // 3. Multi-Band 6-Level Laplacian Pyramid Fusion (halo-free across focus depth transitions!)
    let num_levels = 6usize.min((w.min(h) as f32).log2().floor() as usize).max(2);
    on_progress(0.58, "Blending 6-level Laplacian focus pyramid...");

    let mut level_dims: Vec<(usize, usize)> = Vec::with_capacity(num_levels);
    let (mut cw, mut ch) = (w, h);
    for _ in 0..num_levels {
        level_dims.push((cw, ch));
        cw = (cw / 2).max(1);
        ch = (ch / 2).max(1);
    }

    let mut acc_pyr: Vec<Vec<[f32; 3]>> = level_dims
        .iter()
        .map(|&(lw, lh)| vec![[0.0_f32; 3]; lw * lh])
        .collect();

    for k in 0..n_frames {
        on_progress(
            0.60 + 0.30 * (k as f32 / n_frames as f32),
            &format!("Fusing focus pyramid band {}/{n_frames}...", k + 1),
        );
        // Build Gaussian pyramid of image k & weight map k
        let mut g_img: Vec<Vec<[f32; 3]>> = Vec::with_capacity(num_levels);
        let mut g_wt: Vec<Vec<f32>> = Vec::with_capacity(num_levels);

        g_img.push(
            aligned[k]
                .pixels
                .par_iter()
                .map(|p| [p[0], p[1], p[2]])
                .collect(),
        );
        g_wt.push(weights[k].clone());

        for lvl in 1..num_levels {
            let (pw, ph) = level_dims[lvl - 1];
            let (_, _, next_img) = downsample_rgba_2x(&g_img[lvl - 1], pw, ph);
            let (_, _, next_wt) = downsample_2x(&g_wt[lvl - 1], pw, ph);
            g_img.push(next_img);
            g_wt.push(next_wt);
        }

        // Accumulate weighted Laplacian bands into acc_pyr
        for lvl in 0..(num_levels - 1) {
            let (lw, lh) = level_dims[lvl];
            let (nw, nh) = level_dims[lvl + 1];
            let up = upsample_rgba(&g_img[lvl + 1], nw, nh, lw, lh);
            let curr = &g_img[lvl];
            let wt = &g_wt[lvl];
            acc_pyr[lvl]
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, dst)| {
                    let w_i = wt[i];
                    dst[0] += (curr[i][0] - up[i][0]) * w_i;
                    dst[1] += (curr[i][1] - up[i][1]) * w_i;
                    dst[2] += (curr[i][2] - up[i][2]) * w_i;
                });
        }
        // Coarsest residual band
        let top = num_levels - 1;
        let curr = &g_img[top];
        let wt = &g_wt[top];
        acc_pyr[top]
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, dst)| {
                let w_i = wt[i];
                dst[0] += curr[i][0] * w_i;
                dst[1] += curr[i][1] * w_i;
                dst[2] += curr[i][2] * w_i;
            });
    }

    // 4. Collapse blended Laplacian pyramid from coarsest -> finest
    on_progress(0.94, "Reconstructing 32-bit focus-stacked image...");
    let mut recon = acc_pyr[num_levels - 1].clone();
    for lvl in (0..(num_levels - 1)).rev() {
        let (lw, lh) = level_dims[lvl];
        let (cw, ch) = level_dims[lvl + 1];
        let up = upsample_rgba(&recon, cw, ch, lw, lh);
        let band = &acc_pyr[lvl];
        recon = up
            .par_iter()
            .zip(band.par_iter())
            .map(|(u, b)| [u[0] + b[0], u[1] + b[1], u[2] + b[2]])
            .collect();
    }

    // Envelope anti-ringing guard: clamp each pixel cleanly within the min/max envelope of aligned frames
    let pixels: Vec<[f32; 4]> = recon
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            let mut mn = [f32::INFINITY; 3];
            let mut mx = [0.0_f32; 3];
            for f in &aligned {
                let fp = f.pixels[i];
                for c in 0..3 {
                    mn[c] = mn[c].min(fp[c]);
                    mx[c] = mx[c].max(fp[c]);
                }
            }
            [
                p[0].clamp(mn[0].max(0.0), mx[0]),
                p[1].clamp(mn[1].max(0.0), mx[1]),
                p[2].clamp(mn[2].max(0.0), mx[2]),
                1.0,
            ]
        })
        .collect();

    on_progress(1.0, "Focus Stack complete.");
    Ok(FocusStackResult {
        image: LinearImage {
            width: frames[0].width,
            height: frames[0].height,
            pixels,
        },
        depth_map,
        alignments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_blur_3x3(img: &LinearImage, passes: usize) -> LinearImage {
        let w = img.width as usize;
        let h = img.height as usize;
        let mut cur = img.pixels.clone();
        let mut next = vec![[0.0_f32; 4]; w * h];
        for _ in 0..passes {
            for y in 0..h {
                for x in 0..w {
                    let mut acc = [0.0_f32; 3];
                    for dy in -1isize..=1 {
                        let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                        for dx in -1isize..=1 {
                            let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                            let p = cur[ny * w + nx];
                            acc[0] += p[0];
                            acc[1] += p[1];
                            acc[2] += p[2];
                        }
                    }
                    next[y * w + x] = [acc[0] / 9.0, acc[1] / 9.0, acc[2] / 9.0, 1.0];
                }
            }
            std::mem::swap(&mut cur, &mut next);
        }
        LinearImage {
            width: img.width,
            height: img.height,
            pixels: cur,
        }
    }

    #[test]
    fn test_focus_stack_merges_three_depth_planes_and_depth_map() {
        // Build a 192x128 synthetic scene with crisp high-frequency checkerboard in 3 vertical bands:
        // Left = Near (frame 0 sharp), Center = Mid (frame 1 sharp), Right = Far (frame 2 sharp)
        let (w, h) = (192u32, 128u32);
        let mut sharp = LinearImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let chk = (((x / 4) + (y / 4)) % 2 == 0) as i32 as f32;
                let base = 0.15 + 0.70 * chk;
                sharp.set_pixel(x, y, [base, base * 0.9, base * 0.8, 1.0]);
            }
        }
        let blurred = box_blur_3x3(&sharp, 8);

        let make_plane = |x_start: u32, x_end: u32| -> LinearImage {
            let mut out = blurred.clone();
            for y in 0..h {
                for x in x_start..x_end {
                    out.set_pixel(x, y, sharp.pixel(x, y));
                }
            }
            out
        };

        let frames = vec![
            make_plane(0, 64),
            make_plane(64, 128),
            make_plane(128, 192),
        ];

        let res = merge_focus_stack_linear(&frames, |_, _| {}).expect("focus stack failed");
        assert_eq!((res.image.width, res.image.height), (w, h));
        // Depth map must pick frame 0 on left, frame 1 in center, frame 2 on right!
        assert_eq!(res.depth_map[(64 * w + 32) as usize], 0);
        assert_eq!(res.depth_map[(64 * w + 96) as usize], 1);
        assert_eq!(res.depth_map[(64 * w + 160) as usize], 2);

        // Resulting image must have high sharpness across ALL 3 bands!
        let merged_sharp = compute_focus_sharpness_map(&res.image);
        let avg_left: f32 = (20..44).map(|x| merged_sharp[(64 * w + x) as usize]).sum::<f32>() / 24.0;
        let avg_mid: f32 = (84..108).map(|x| merged_sharp[(64 * w + x) as usize]).sum::<f32>() / 24.0;
        let avg_right: f32 = (148..172).map(|x| merged_sharp[(64 * w + x) as usize]).sum::<f32>() / 24.0;
        assert!(avg_left > 0.12 && avg_mid > 0.12 && avg_right > 0.12, "sharpness=({avg_left}, {avg_mid}, {avg_right})");
    }
}
