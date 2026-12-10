//! Multi-scale Difference-of-Gaussians (DoG) keypoint detector with sub-pixel refinement,
//! dominant orientation assignment, 128-D RootSIFT descriptor, and symmetric Lowe ratio matching.

use rayon::prelude::*;
use std::f32::consts::{PI, TAU};

/// A scale- and rotation-invariant feature keypoint with a 128-D RootSIFT descriptor.
#[derive(Debug, Clone)]
pub struct Keypoint {
    /// Sub-pixel X coordinate in the proxy image space.
    pub x: f32,
    /// Sub-pixel Y coordinate in the proxy image space.
    pub y: f32,
    /// Characteristic scale sigma (in proxy pixels).
    pub scale: f32,
    /// Dominant gradient orientation in `[0, 2*PI)`.
    pub angle: f32,
    /// Absolute DoG extremum response strength.
    pub response: f32,
    /// L2-normalized 128-D RootSIFT descriptor.
    pub descriptor: [f32; 128],
}

#[derive(Debug, Clone)]
pub struct FeatureConfig {
    pub num_octaves: usize,
    pub scales_per_octave: usize,
    pub base_sigma: f32,
    pub contrast_threshold: f32,
    pub edge_ratio_threshold: f32,
    pub max_keypoints: usize,
    pub grid_cols: usize,
    pub grid_rows: usize,
}

impl Default for FeatureConfig {
    fn default() -> Self {
        Self {
            num_octaves: 5,
            scales_per_octave: 3,
            base_sigma: 1.6,
            contrast_threshold: 0.005,
            edge_ratio_threshold: 12.0,
            max_keypoints: 2500,
            grid_cols: 8,
            grid_rows: 6,
        }
    }
}

struct ImageF32 {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

impl ImageF32 {
    #[inline]
    fn get(&self, x: isize, y: isize) -> f32 {
        let cx = x.clamp(0, self.w as isize - 1) as usize;
        let cy = y.clamp(0, self.h as isize - 1) as usize;
        self.data[cy * self.w + cx]
    }
}

fn gaussian_kernel_1d(sigma: f32) -> Vec<f32> {
    let radius = (sigma * 3.0).ceil().max(1.0) as isize;
    let mut k = Vec::with_capacity((2 * radius + 1) as usize);
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0_f32;
    for i in -radius..=radius {
        let v = (-(i * i) as f32 * inv_2s2).exp();
        k.push(v);
        sum += v;
    }
    for v in &mut k {
        *v /= sum;
    }
    k
}

fn gaussian_blur(src: &ImageF32, sigma: f32) -> ImageF32 {
    if sigma < 1e-3 {
        return ImageF32 {
            w: src.w,
            h: src.h,
            data: src.data.clone(),
        };
    }
    let k = gaussian_kernel_1d(sigma);
    let r = (k.len() / 2) as isize;
    let (w, h) = (src.w, src.h);

    // Horizontal pass
    let tmp: Vec<f32> = (0..h)
        .into_par_iter()
        .flat_map(|y| {
            let row = y * w;
            let mut out_row = vec![0.0_f32; w];
            for x in 0..w {
                let mut acc = 0.0_f32;
                for (ki, &kv) in k.iter().enumerate() {
                    let sx = (x as isize + ki as isize - r).clamp(0, w as isize - 1) as usize;
                    acc += src.data[row + sx] * kv;
                }
                out_row[x] = acc;
            }
            out_row
        })
        .collect();

    // Vertical pass
    let data: Vec<f32> = (0..h)
        .into_par_iter()
        .flat_map(|y| {
            let mut out_row = vec![0.0_f32; w];
            for x in 0..w {
                let mut acc = 0.0_f32;
                for (ki, &kv) in k.iter().enumerate() {
                    let sy = (y as isize + ki as isize - r).clamp(0, h as isize - 1) as usize;
                    acc += tmp[sy * w + x] * kv;
                }
                out_row[x] = acc;
            }
            out_row
        })
        .collect();

    ImageF32 { w, h, data }
}

fn downsample_2x(src: &ImageF32) -> ImageF32 {
    let nw = (src.w / 2).max(1);
    let nh = (src.h / 2).max(1);
    let mut data = Vec::with_capacity(nw * nh);
    for y in 0..nh {
        let sy = (y * 2).min(src.h - 1);
        for x in 0..nw {
            let sx = (x * 2).min(src.w - 1);
            data.push(src.data[sy * src.w + sx]);
        }
    }
    ImageF32 {
        w: nw,
        h: nh,
        data,
    }
}

/// Detects spatially balanced DoG keypoints and computes 128-D RootSIFT descriptors.
pub fn detect_and_describe(
    width: u32,
    height: u32,
    luminance: &[f32],
    cfg: &FeatureConfig,
) -> Vec<Keypoint> {
    let (w, h) = (width as usize, height as usize);
    if w < 16 || h < 16 || luminance.len() != w * h {
        return Vec::new();
    }

    let s = cfg.scales_per_octave;
    let k_step = 2.0_f32.powf(1.0 / s as f32);
    let num_gauss = s + 3;

    // Precompute incremental sigmas within an octave
    let mut inc_sigmas = vec![0.0_f32; num_gauss];
    inc_sigmas[0] = cfg.base_sigma;
    for i in 1..num_gauss {
        let prev = cfg.base_sigma * k_step.powi((i - 1) as i32);
        let curr = cfg.base_sigma * k_step.powi(i as i32);
        inc_sigmas[i] = (curr * curr - prev * prev).max(0.0).sqrt();
    }

    let mut base_img = gaussian_blur(
        &ImageF32 {
            w,
            h,
            data: luminance.to_vec(),
        },
        (cfg.base_sigma * cfg.base_sigma - 0.25).max(0.1).sqrt(),
    );

    let mut raw_candidates: Vec<Keypoint> = Vec::new();
    let edge_thresh = (cfg.edge_ratio_threshold + 1.0).powi(2) / cfg.edge_ratio_threshold;
    let peak_thresh = cfg.contrast_threshold / s as f32;

    for octave in 0..cfg.num_octaves {
        if base_img.w < 16 || base_img.h < 16 {
            break;
        }

        let mut gauss = Vec::with_capacity(num_gauss);
        gauss.push(ImageF32 {
            w: base_img.w,
            h: base_img.h,
            data: base_img.data.clone(),
        });
        for i in 1..num_gauss {
            let next = gaussian_blur(&gauss[i - 1], inc_sigmas[i]);
            gauss.push(next);
        }

        // Build DoG stack (s + 2 images)
        let mut dogs = Vec::with_capacity(num_gauss - 1);
        for i in 0..(num_gauss - 1) {
            let data: Vec<f32> = gauss[i + 1]
                .data
                .iter()
                .zip(&gauss[i].data)
                .map(|(a, b)| a - b)
                .collect();
            dogs.push(ImageF32 {
                w: base_img.w,
                h: base_img.h,
                data,
            });
        }

        let oct_scale = (1u32 << octave) as f32;
        let ow = base_img.w;
        let oh = base_img.h;

        // Detect 3D extrema in DoG[1..=s]
        for sc in 1..=s {
            let prev = &dogs[sc - 1];
            let curr = &dogs[sc];
            let next = &dogs[sc + 1];
            let g_img = &gauss[sc];
            let local_sigma = cfg.base_sigma * k_step.powi(sc as i32);

            let margin = 4usize;
            if ow <= 2 * margin || oh <= 2 * margin {
                continue;
            }

            let found: Vec<Keypoint> = (margin..(oh - margin))
                .into_par_iter()
                .flat_map(|y| {
                    let mut row_kps = Vec::new();
                    for x in margin..(ow - margin) {
                        let val = curr.data[y * ow + x];
                        if val.abs() < peak_thresh {
                            continue;
                        }
                        if !is_extremum_3x3x3(prev, curr, next, x, y, val) {
                            continue;
                        }

                        // Sub-pixel 2D quadratic refinement + Hessian edge rejection
                        let dxx = curr.get(x as isize + 1, y as isize)
                            + curr.get(x as isize - 1, y as isize)
                            - 2.0 * val;
                        let dyy = curr.get(x as isize, y as isize + 1)
                            + curr.get(x as isize, y as isize - 1)
                            - 2.0 * val;
                        let dxy = 0.25
                            * (curr.get(x as isize + 1, y as isize + 1)
                                - curr.get(x as isize - 1, y as isize + 1)
                                - curr.get(x as isize + 1, y as isize - 1)
                                + curr.get(x as isize - 1, y as isize - 1));

                        let trace = dxx + dyy;
                        let det = dxx * dyy - dxy * dxy;
                        if det <= 1e-12 || (trace * trace) / det >= edge_thresh {
                            continue;
                        }

                        let dx = 0.5
                            * (curr.get(x as isize + 1, y as isize)
                                - curr.get(x as isize - 1, y as isize));
                        let dy = 0.5
                            * (curr.get(x as isize, y as isize + 1)
                                - curr.get(x as isize, y as isize - 1));

                        let off_x = -(dyy * dx - dxy * dy) / det;
                        let off_y = -(-dxy * dx + dxx * dy) / det;
                        if off_x.abs() > 0.75 || off_y.abs() > 0.75 {
                            continue;
                        }

                        let refined_val = val + 0.5 * (dx * off_x + dy * off_y);
                        if refined_val.abs() < cfg.contrast_threshold {
                            continue;
                        }

                        let rx = x as f32 + off_x;
                        let ry = y as f32 + off_y;
                        let angle = compute_dominant_orientation(g_img, rx, ry, local_sigma);
                        let desc = compute_rootsift_descriptor(g_img, rx, ry, local_sigma, angle);

                        row_kps.push(Keypoint {
                            x: rx * oct_scale,
                            y: ry * oct_scale,
                            scale: local_sigma * oct_scale,
                            angle,
                            response: refined_val.abs(),
                            descriptor: desc,
                        });
                    }
                    row_kps
                })
                .collect();

            raw_candidates.extend(found);
        }

        // Next octave starts from Gaussian image at index `s` (2x sigma) downsampled by 2x
        base_img = downsample_2x(&gauss[s]);
    }

    // Spatial grid bucketing so keypoints cover the entire image uniformly
    spatial_bucket_select(raw_candidates, width, height, cfg)
}

#[inline]
fn is_extremum_3x3x3(
    prev: &ImageF32,
    curr: &ImageF32,
    next: &ImageF32,
    x: usize,
    y: usize,
    val: f32,
) -> bool {
    let w = curr.w;
    let is_max = val > 0.0;
    for dy in -1isize..=1 {
        let row = (y as isize + dy) as usize * w;
        for dx in -1isize..=1 {
            let idx = row + (x as isize + dx) as usize;
            let p = prev.data[idx];
            let n = next.data[idx];
            if is_max {
                if p >= val || n >= val {
                    return false;
                }
                if (dx != 0 || dy != 0) && curr.data[idx] >= val {
                    return false;
                }
            } else {
                if p <= val || n <= val {
                    return false;
                }
                if (dx != 0 || dy != 0) && curr.data[idx] <= val {
                    return false;
                }
            }
        }
    }
    true
}

fn compute_dominant_orientation(img: &ImageF32, cx: f32, cy: f32, sigma: f32) -> f32 {
    const BINS: usize = 36;
    let mut hist = [0.0_f32; BINS];
    let radius = (sigma * 3.0).ceil().clamp(2.0, 16.0) as isize;
    let inv_2s2 = 1.0 / (2.0 * (1.5 * sigma).powi(2));
    let ix = cx.round() as isize;
    let iy = cy.round() as isize;

    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let r2 = (dx * dx + dy * dy) as f32;
            if r2 > (radius * radius) as f32 {
                continue;
            }
            let x = ix + dx;
            let y = iy + dy;
            let gx = img.get(x + 1, y) - img.get(x - 1, y);
            let gy = img.get(x, y + 1) - img.get(x, y - 1);
            let mag = gx.hypot(gy);
            let w = (-r2 * inv_2s2).exp();
            let mut ang = gy.atan2(gx);
            if ang < 0.0 {
                ang += TAU;
            }
            let bin = ((ang / TAU) * BINS as f32).floor() as usize % BINS;
            hist[bin] += mag * w;
        }
    }

    // Smooth circular histogram once with [0.25, 0.5, 0.25]
    let mut smooth = [0.0_f32; BINS];
    for i in 0..BINS {
        smooth[i] = 0.25 * hist[(i + BINS - 1) % BINS] + 0.5 * hist[i] + 0.25 * hist[(i + 1) % BINS];
    }

    let mut best_bin = 0usize;
    let mut best_val = -1.0_f32;
    for (i, &v) in smooth.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_bin = i;
        }
    }

    // Parabolic peak interpolation
    let l = smooth[(best_bin + BINS - 1) % BINS];
    let c = smooth[best_bin];
    let r = smooth[(best_bin + 1) % BINS];
    let denom = l - 2.0 * c + r;
    let delta = if denom.abs() > 1e-8 {
        0.5 * (l - r) / denom
    } else {
        0.0
    };
    let mut angle = ((best_bin as f32 + 0.5 + delta) / BINS as f32) * TAU;
    if angle < 0.0 {
        angle += TAU;
    }
    angle % TAU
}

fn compute_rootsift_descriptor(
    img: &ImageF32,
    cx: f32,
    cy: f32,
    sigma: f32,
    angle: f32,
) -> [f32; 128] {
    let mut hist = [0.0_f32; 128];
    let cos_a = angle.cos();
    let sin_a = angle.sin();
    let cell_width = (3.0 * sigma).max(2.0);
    let radius = (cell_width * 2.0 * std::f32::consts::SQRT_2 + 0.5).ceil().min(28.0) as isize;
    let inv_2s2 = 1.0 / (2.0 * 2.0 * 2.0); // sigma = 2.0 cells (half of 4x4 grid)
    let ix = cx.round() as isize;
    let iy = cy.round() as isize;

    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let rx = (dx as f32 * cos_a + dy as f32 * sin_a) / cell_width;
            let ry = (-dx as f32 * sin_a + dy as f32 * cos_a) / cell_width;
            let bx = rx + 1.5;
            let by = ry + 1.5;
            if bx <= -1.0 || bx >= 4.0 || by <= -1.0 || by >= 4.0 {
                continue;
            }

            let x = ix + dx;
            let y = iy + dy;
            let gx = img.get(x + 1, y) - img.get(x - 1, y);
            let gy = img.get(x, y + 1) - img.get(x, y - 1);
            let mag = gx.hypot(gy);
            let weight = (-(rx * rx + ry * ry) * inv_2s2).exp() * mag;

            let mut ori = gy.atan2(gx) - angle;
            while ori < 0.0 {
                ori += TAU;
            }
            while ori >= TAU {
                ori -= TAU;
            }
            let bo = (ori / TAU) * 8.0;

            // Trilinear interpolation into 4x4x8 bins
            let x0 = bx.floor() as isize;
            let y0 = by.floor() as isize;
            let o0 = bo.floor() as isize;
            let fx = bx - x0 as f32;
            let fy = by - y0 as f32;
            let fo = bo - o0 as f32;

            for iy_off in 0..=1 {
                let yy = y0 + iy_off;
                if !(0..4).contains(&yy) {
                    continue;
                }
                let wy = if iy_off == 0 { 1.0 - fy } else { fy };
                for ix_off in 0..=1 {
                    let xx = x0 + ix_off;
                    if !(0..4).contains(&xx) {
                        continue;
                    }
                    let wx = if ix_off == 0 { 1.0 - fx } else { fx };
                    for io_off in 0..=1 {
                        let oo = (o0 + io_off).rem_euclid(8) as usize;
                        let wo = if io_off == 0 { 1.0 - fo } else { fo };
                        let idx = ((yy as usize * 4 + xx as usize) * 8) + oo;
                        hist[idx] += weight * wx * wy * wo;
                    }
                }
            }
        }
    }

    // Standard SIFT L2 normalize -> clamp 0.2 -> RootSIFT (L1 normalize + sqrt -> unit L2)
    let norm2 = hist.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
    for v in &mut hist {
        *v = (*v / norm2).min(0.2);
    }
    let l1 = hist.iter().sum::<f32>().max(1e-8);
    for v in &mut hist {
        *v = (*v / l1).sqrt();
    }
    let _ = PI;
    hist
}

fn spatial_bucket_select(
    candidates: Vec<Keypoint>,
    width: u32,
    height: u32,
    cfg: &FeatureConfig,
) -> Vec<Keypoint> {
    let cols = cfg.grid_cols.max(1);
    let rows = cfg.grid_rows.max(1);
    let num_cells = cols * rows;
    let per_cell = (cfg.max_keypoints / num_cells).max(1);

    let mut buckets: Vec<Vec<Keypoint>> = (0..num_cells).map(|_| Vec::new()).collect();
    let wf = width as f32;
    let hf = height as f32;

    for kp in candidates {
        let cx = ((kp.x / wf) * cols as f32).floor().clamp(0.0, (cols - 1) as f32) as usize;
        let cy = ((kp.y / hf) * rows as f32).floor().clamp(0.0, (rows - 1) as f32) as usize;
        buckets[cy * cols + cx].push(kp);
    }

    let mut selected = Vec::with_capacity(cfg.max_keypoints);
    for mut cell in buckets {
        cell.sort_by(|a, b| b.response.total_cmp(&a.response));
        cell.truncate(per_cell);
        selected.extend(cell);
    }
    selected.sort_by(|a, b| b.response.total_cmp(&a.response));
    selected.truncate(cfg.max_keypoints);
    selected
}

#[inline]
fn l2_sq(a: &[f32; 128], b: &[f32; 128]) -> f32 {
    let mut sum = 0.0_f32;
    for i in 0..128 {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

/// Symmetric cross-checked RootSIFT matching with Lowe's ratio test.
/// Returns `(idx_a, idx_b)` match pairs.
pub fn match_descriptors(a: &[Keypoint], b: &[Keypoint], lowe_ratio: f32) -> Vec<(usize, usize)> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let ratio_sq = lowe_ratio * lowe_ratio;

    // Parallel A -> B nearest & second-nearest
    let best_ab: Vec<(usize, f32, f32)> = a
        .par_iter()
        .map(|ka| {
            let mut best_j = usize::MAX;
            let mut best_d = f32::INFINITY;
            let mut second_d = f32::INFINITY;
            for (j, kb) in b.iter().enumerate() {
                let d = l2_sq(&ka.descriptor, &kb.descriptor);
                if d < best_d {
                    second_d = best_d;
                    best_d = d;
                    best_j = j;
                } else if d < second_d {
                    second_d = d;
                }
            }
            (best_j, best_d, second_d)
        })
        .collect();

    // Parallel B -> A nearest for symmetric cross-check
    let best_ba: Vec<usize> = b
        .par_iter()
        .map(|kb| {
            let mut best_i = usize::MAX;
            let mut best_d = f32::INFINITY;
            for (i, ka) in a.iter().enumerate() {
                let d = l2_sq(&ka.descriptor, &kb.descriptor);
                if d < best_d {
                    best_d = d;
                    best_i = i;
                }
            }
            best_i
        })
        .collect();

    let mut matches = Vec::new();
    for (i, &(j, d1, d2)) in best_ab.iter().enumerate() {
        if j != usize::MAX && d1 < ratio_sq * d2 && best_ba[j] == i {
            matches.push((i, j));
        }
    }
    matches
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dog_rootsift_matches_shifted_synthetic_pattern() {
        let (w, h) = (160u32, 120u32);
        let make_img = |ox: f32, oy: f32| -> Vec<f32> {
            let mut data = vec![0.0_f32; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    let fx = x as f32 - ox;
                    let fy = y as f32 - oy;
                    // Multi-frequency rich texture blobs
                    let v = 0.5
                        + 0.2 * (fx * 0.17).sin() * (fy * 0.23).cos()
                        + 0.15 * ((fx * 0.09 + fy * 0.13).cos())
                        + 0.15 * (((fx - 80.0).powi(2) + (fy - 60.0).powi(2)) * -0.004).exp()
                            * (fx * 0.4).sin();
                    data[(y * w + x) as usize] = v.clamp(0.0, 1.0);
                }
            }
            data
        };

        let img_a = make_img(0.0, 0.0);
        let img_b = make_img(12.0, -5.0);
        let cfg = FeatureConfig {
            contrast_threshold: 0.005,
            ..Default::default()
        };
        let kps_a = detect_and_describe(w, h, &img_a, &cfg);
        let kps_b = detect_and_describe(w, h, &img_b, &cfg);
        assert!(kps_a.len() >= 15, "kps_a={}", kps_a.len());
        assert!(kps_b.len() >= 15, "kps_b={}", kps_b.len());

        let matches = match_descriptors(&kps_a, &kps_b, 0.8);
        assert!(matches.len() >= 8, "matches={}", matches.len());
        let good = matches
            .iter()
            .filter(|&&(ia, ib)| {
                let dx = kps_b[ib].x - kps_a[ia].x;
                let dy = kps_b[ib].y - kps_a[ia].y;
                (dx - 12.0).abs() < 1.5 && (dy - (-5.0)).abs() < 1.5
            })
            .count();
        assert!(good >= 6, "good={good} / {}", matches.len());
    }
}
