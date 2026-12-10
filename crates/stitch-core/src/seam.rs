//! Cylindrical ±180° Boykov-Kolmogorov / Dinic hybrid grid min-cut seam finder
//! with alpha-expansion and HDR bright-source veto.

use std::collections::VecDeque;

/// Per-pixel radiometric validity flags carried from RAW mosaic -> HDR merge -> warp.
pub const MASK_VALID: u8 = 0b0000_0001;
/// Set when even the shortest exposure bracket clipped (>= saturation threshold); radiance is a lower bound.
pub const MASK_CLIPPED_LOWER_BOUND: u8 = 0b0000_0010;

pub const NO_VIEW: u16 = u16::MAX;

#[derive(Debug, Clone)]
pub struct CoarseWarpedView {
    pub view_id: u16,
    /// `width * height` linear scene-referred RGB pixels on the coarse equirectangular seam canvas.
    pub linear_rgb: Vec<[f32; 3]>,
    /// Bitmask of `MASK_VALID | MASK_CLIPPED_LOWER_BOUND`.
    pub validity: Vec<u8>,
    /// Normalized distance-to-fov-center weight in `[0, 1]` (1.0 at optical axis, 0.0 at sensor edge).
    pub center_weight: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct SeamConfig {
    /// Coarse equirectangular dimensions (e.g., 2048 x 1024).
    pub width: usize,
    pub height: usize,
    /// True for full 360-degree panoramas: connects column `(width - 1) <-> column 0`.
    pub wrap_horizontal_360: bool,
    /// Scene-linear luminance above which seams are strictly forbidden from cutting across a light source.
    pub bright_source_luminance: f32,
    /// Number of alpha-expansion sweeps across all overlapping views.
    pub max_sweeps: usize,
}

impl Default for SeamConfig {
    fn default() -> Self {
        Self {
            width: 2048,
            height: 1024,
            wrap_horizontal_360: true,
            bright_source_luminance: 16.0,
            max_sweeps: 2,
        }
    }
}

#[inline]
fn luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
fn reinhard_tonemap(rgb: [f32; 3]) -> [f32; 3] {
    [
        rgb[0] / (1.0 + rgb[0].max(0.0)),
        rgb[1] / (1.0 + rgb[1].max(0.0)),
        rgb[2] / (1.0 + rgb[2].max(0.0)),
    ]
}

fn transition_cost(
    views: &[CoarseWarpedView],
    a: usize,
    b: usize,
    p: usize,
    q: usize,
    bright_thresh: f32,
) -> f32 {
    if a == b {
        return 0.0;
    }
    let va = &views[a];
    let vb = &views[b];

    if (va.validity[p] & MASK_VALID) == 0
        || (vb.validity[q] & MASK_VALID) == 0
        || (va.validity[q] & MASK_VALID) == 0
        || (vb.validity[p] & MASK_VALID) == 0
    {
        return 1e6;
    }

    let rgb_ap = va.linear_rgb[p];
    let rgb_bp = vb.linear_rgb[p];
    let rgb_aq = va.linear_rgb[q];
    let rgb_bq = vb.linear_rgb[q];

    let max_lum = luminance(rgb_ap)
        .max(luminance(rgb_bp))
        .max(luminance(rgb_aq))
        .max(luminance(rgb_bq));

    let any_clipped = ((va.validity[p] | vb.validity[p] | va.validity[q] | vb.validity[q])
        & MASK_CLIPPED_LOWER_BOUND)
        != 0;

    if any_clipped || max_lum >= bright_thresh {
        return 1e5 + max_lum * 10.0;
    }

    let tap = reinhard_tonemap(rgb_ap);
    let tbp = reinhard_tonemap(rgb_bp);
    let taq = reinhard_tonemap(rgb_aq);
    let tbq = reinhard_tonemap(rgb_bq);

    let diff_p = ((tap[0] - tbp[0]).powi(2) + (tap[1] - tbp[1]).powi(2) + (tap[2] - tbp[2]).powi(2))
        .sqrt();
    let diff_q = ((taq[0] - tbq[0]).powi(2) + (taq[1] - tbq[1]).powi(2) + (taq[2] - tbq[2]).powi(2))
        .sqrt();

    let grad_p_q = ((tap[0] - taq[0]).abs() + (tbp[0] - tbq[0]).abs()) * 0.5 + 0.02;
    ((diff_p + diff_q) * 0.5) / grad_p_q + 1e-4
}

/// Grid-specialized 4-connected cylindrical s-t min-cut solver.
/// Directions: 0 = +X (East, wraps 360), 1 = -X (West, wraps 360), 2 = +Y (South), 3 = -Y (North).
struct GridMaxFlow {
    w: usize,
    h: usize,
    wrap_x: bool,
    cap: Vec<[f32; 4]>,
    tr_cap: Vec<f32>,
    level: Vec<i32>,
    iter_ptr: Vec<u8>,
}

impl GridMaxFlow {
    fn new(w: usize, h: usize, wrap_x: bool) -> Self {
        let n = w * h;
        Self {
            w,
            h,
            wrap_x,
            cap: vec![[0.0; 4]; n],
            tr_cap: vec![0.0; n],
            level: vec![-1; n],
            iter_ptr: vec![0; n],
        }
    }

    fn reset(&mut self) {
        self.cap.fill([0.0; 4]);
        self.tr_cap.fill(0.0);
    }

    #[inline]
    fn add_tweights(&mut self, node: usize, source_cap: f32, sink_cap: f32) {
        self.tr_cap[node] += source_cap - sink_cap;
    }

    #[inline]
    fn neighbor(&self, idx: usize, dir: u8) -> Option<(usize, u8)> {
        let x = idx % self.w;
        let y = idx / self.w;
        match dir {
            0 => {
                if x + 1 < self.w {
                    Some((idx + 1, 1))
                } else if self.wrap_x {
                    Some((y * self.w, 1))
                } else {
                    None
                }
            }
            1 => {
                if x > 0 {
                    Some((idx - 1, 0))
                } else if self.wrap_x {
                    Some((y * self.w + (self.w - 1), 0))
                } else {
                    None
                }
            }
            2 => (y + 1 < self.h).then(|| (idx + self.w, 3)),
            3 => (y > 0).then(|| (idx - self.w, 2)),
            _ => None,
        }
    }

    fn add_pairwise_term(
        &mut self,
        p: usize,
        dir_from_p: u8,
        e00: f32,
        e01: f32,
        e10: f32,
        e11: f32,
    ) {
        let Some((q, _rev_dir)) = self.neighbor(p, dir_from_p) else {
            return;
        };
        self.add_tweights(p, e10, e00);
        self.add_tweights(q, 0.0, e10 - e11);
        let c_pq = (e01 + e10 - e00 - e11).max(0.0);
        self.cap[p][dir_from_p as usize] += c_pq;
    }

    fn solve_source_partition(&mut self) -> Vec<bool> {
        let n = self.w * self.h;
        let mut queue = VecDeque::with_capacity(n / 4);
        const EPS: f32 = 1e-6;

        loop {
            self.level.fill(-1);
            queue.clear();
            let mut sink_reached = false;

            for i in 0..n {
                if self.tr_cap[i] > EPS {
                    self.level[i] = 0;
                    queue.push_back(i);
                }
            }

            while let Some(u) = queue.pop_front() {
                if self.tr_cap[u] < -EPS {
                    sink_reached = true;
                }
                let next_lvl = self.level[u] + 1;
                for dir in 0..4u8 {
                    if self.cap[u][dir as usize] > EPS {
                        if let Some((v, _)) = self.neighbor(u, dir) {
                            if self.level[v] < 0 {
                                self.level[v] = next_lvl;
                                queue.push_back(v);
                            }
                        }
                    }
                }
            }

            if !sink_reached {
                break;
            }

            self.iter_ptr.fill(0);
            for start in 0..n {
                if self.tr_cap[start] > EPS {
                    while self.tr_cap[start] > EPS {
                        let pushed = self.dfs_augment(start, self.tr_cap[start]);
                        if pushed <= EPS {
                            break;
                        }
                        self.tr_cap[start] -= pushed;
                    }
                }
            }
        }

        self.level.iter().map(|&lvl| lvl >= 0).collect()
    }

    fn dfs_augment(&mut self, u: usize, flow_in: f32) -> f32 {
        const EPS: f32 = 1e-6;
        if self.tr_cap[u] < -EPS {
            let absorb = flow_in.min(-self.tr_cap[u]);
            self.tr_cap[u] += absorb;
            return absorb;
        }

        while self.iter_ptr[u] < 4 {
            let dir = self.iter_ptr[u];
            let rem_cap = self.cap[u][dir as usize];
            if rem_cap > EPS {
                if let Some((v, rev_dir)) = self.neighbor(u, dir) {
                    if self.level[v] == self.level[u] + 1 {
                        let pushed = self.dfs_augment(v, flow_in.min(rem_cap));
                        if pushed > EPS {
                            self.cap[u][dir as usize] -= pushed;
                            self.cap[v][rev_dir as usize] += pushed;
                            return pushed;
                        }
                    }
                }
            }
            self.iter_ptr[u] += 1;
        }
        0.0
    }
}

/// Solves global multi-view seam labeling across the coarse equirectangular grid with 360 wrap.
/// Returns a `width * height` vector mapping each pixel to an index in `0..views.len()`, or `NO_VIEW`.
pub fn compute_multiview_seams(views: &[CoarseWarpedView], cfg: &SeamConfig) -> Vec<u16> {
    let n = cfg.width * cfg.height;
    let mut labels = vec![NO_VIEW; n];
    if views.is_empty() {
        return labels;
    }

    for p in 0..n {
        let mut best_score = -1.0_f32;
        for (k, v) in views.iter().enumerate() {
            let val = v.validity[p];
            if (val & MASK_VALID) != 0 {
                let unclipped_bonus = if (val & MASK_CLIPPED_LOWER_BOUND) == 0 {
                    2.0
                } else {
                    0.0
                };
                let score = v.center_weight[p] + unclipped_bonus;
                if score > best_score {
                    best_score = score;
                    labels[p] = k as u16;
                }
            }
        }
    }

    if views.len() == 1 {
        return labels;
    }

    let mut solver = GridMaxFlow::new(cfg.width, cfg.height, cfg.wrap_horizontal_360);

    for _sweep in 0..cfg.max_sweeps {
        let mut changed_in_sweep = false;

        for alpha in 0..views.len() {
            solver.reset();
            let alpha_u16 = alpha as u16;

            for p in 0..n {
                let curr = labels[p];
                if curr == NO_VIEW || curr == alpha_u16 {
                    solver.add_tweights(p, 1e7, 0.0);
                    continue;
                }

                let curr_idx = curr as usize;
                let alpha_valid = (views[alpha].validity[p] & MASK_VALID) != 0;
                if !alpha_valid {
                    solver.add_tweights(p, 1e7, 0.0);
                    continue;
                }

                let cost_keep = 0.02 * (1.0 - views[curr_idx].center_weight[p])
                    + if (views[curr_idx].validity[p] & MASK_CLIPPED_LOWER_BOUND) != 0 {
                        5.0
                    } else {
                        0.0
                    };
                let cost_alpha = 0.02 * (1.0 - views[alpha].center_weight[p])
                    + if (views[alpha].validity[p] & MASK_CLIPPED_LOWER_BOUND) != 0 {
                        5.0
                    } else {
                        0.0
                    };

                solver.add_tweights(p, cost_alpha, cost_keep);
            }

            for y in 0..cfg.height {
                let x_limit = if cfg.wrap_horizontal_360 {
                    cfg.width
                } else {
                    cfg.width - 1
                };
                for x in 0..x_limit {
                    let p = y * cfg.width + x;
                    let q = y * cfg.width + ((x + 1) % cfg.width);
                    add_expansion_edge(
                        &mut solver,
                        views,
                        &labels,
                        alpha,
                        p,
                        q,
                        0,
                        cfg.bright_source_luminance,
                    );
                }
                if y + 1 < cfg.height {
                    for x in 0..cfg.width {
                        let p = y * cfg.width + x;
                        let q = (y + 1) * cfg.width + x;
                        add_expansion_edge(
                            &mut solver,
                            views,
                            &labels,
                            alpha,
                            p,
                            q,
                            2,
                            cfg.bright_source_luminance,
                        );
                    }
                }
            }

            let keep_source = solver.solve_source_partition();
            for p in 0..n {
                if !keep_source[p]
                    && labels[p] != NO_VIEW
                    && labels[p] != alpha_u16
                    && (views[alpha].validity[p] & MASK_VALID) != 0
                {
                    labels[p] = alpha_u16;
                    changed_in_sweep = true;
                }
            }
        }

        if !changed_in_sweep {
            break;
        }
    }

    labels
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn add_expansion_edge(
    solver: &mut GridMaxFlow,
    views: &[CoarseWarpedView],
    labels: &[u16],
    alpha: usize,
    p: usize,
    q: usize,
    dir: u8,
    bright_thresh: f32,
) {
    let lp = labels[p];
    let lq = labels[q];
    if lp == NO_VIEW || lq == NO_VIEW {
        return;
    }
    let lp_idx = lp as usize;
    let lq_idx = lq as usize;

    let e00 = transition_cost(views, lp_idx, lq_idx, p, q, bright_thresh);
    let e01 = transition_cost(views, lp_idx, alpha, p, q, bright_thresh);
    let e10 = transition_cost(views, alpha, lq_idx, p, q, bright_thresh);
    let e11 = 0.0;

    let e00_clamped = e00.min(e01 + e10);
    solver.add_pairwise_term(p, dir, e00_clamped, e01, e10, e11);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_view(
        id: u16,
        w: usize,
        h: usize,
        valid_fn: impl Fn(usize, usize) -> bool,
        rgb_fn: impl Fn(usize, usize) -> [f32; 3],
        cw_fn: impl Fn(usize, usize) -> f32,
    ) -> CoarseWarpedView {
        let mut linear_rgb = Vec::with_capacity(w * h);
        let mut validity = Vec::with_capacity(w * h);
        let mut center_weight = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                linear_rgb.push(rgb_fn(x, y));
                validity.push(if valid_fn(x, y) { MASK_VALID } else { 0 });
                center_weight.push(cw_fn(x, y));
            }
        }
        CoarseWarpedView {
            view_id: id,
            linear_rgb,
            validity,
            center_weight,
        }
    }

    #[test]
    fn test_two_view_overlap_clean_split() {
        let (w, h) = (32, 16);
        let v0 = make_view(
            0,
            w,
            h,
            |x, _| x < 24,
            |_, _| [0.5, 0.5, 0.5],
            |x, _| (1.0 - (x as f32 / 24.0)).clamp(0.0, 1.0),
        );
        let v1 = make_view(
            1,
            w,
            h,
            |x, _| x >= 8,
            |_, _| [0.5, 0.5, 0.5],
            |x, _| ((x as f32 - 8.0) / 24.0).clamp(0.0, 1.0),
        );
        let cfg = SeamConfig {
            width: w,
            height: h,
            wrap_horizontal_360: false,
            bright_source_luminance: 16.0,
            max_sweeps: 2,
        };
        let labels = compute_multiview_seams(&[v0, v1], &cfg);
        assert!(labels.iter().all(|&l| l == 0 || l == 1));
        for y in 0..h {
            assert_eq!(labels[y * w], 0);
            assert_eq!(labels[y * w + (w - 1)], 1);
        }
    }

    #[test]
    fn test_cylindrical_360_wrap_continuity() {
        let (w, h) = (32, 16);
        // View 0 covers left+right wrap band [0..12] U [20..32]; View 1 covers middle [8..24].
        let v0 = make_view(
            0,
            w,
            h,
            |x, _| !(12..20).contains(&x),
            |_, _| [0.4, 0.4, 0.4],
            |x, _| {
                let d = x.min(w - x) as f32;
                (1.0 - d / 16.0).clamp(0.0, 1.0)
            },
        );
        let v1 = make_view(
            1,
            w,
            h,
            |x, _| (8..24).contains(&x),
            |_, _| [0.4, 0.4, 0.4],
            |x, _| (1.0 - ((x as f32 - 16.0).abs() / 16.0)).clamp(0.0, 1.0),
        );
        let cfg = SeamConfig {
            width: w,
            height: h,
            wrap_horizontal_360: true,
            bright_source_luminance: 16.0,
            max_sweeps: 2,
        };
        let labels = compute_multiview_seams(&[v0, v1], &cfg);
        // Columns 0 and w-1 are both strictly inside view 0 and connected across the 360 wrap.
        for y in 0..h {
            assert_eq!(labels[y * w], 0);
            assert_eq!(labels[y * w + (w - 1)], 0);
            assert_eq!(labels[y * w + 16], 1);
        }
    }

    #[test]
    fn test_bright_source_veto_avoids_sun_disk() {
        let (w, h) = (32, 16);
        // Overlap across x in [6..26]. A bright sun disk sits right at x in [13..19], y in [5..11],
        // directly over the Voronoi midline x = 16! Seam must route AROUND the sun disk so all sun
        // pixels belong to a single view (no seam cuts through the sun).
        let is_sun = |x: usize, y: usize| (13..=19).contains(&x) && (5..=11).contains(&y);
        let v0 = make_view(
            0,
            w,
            h,
            |x, _| x < 26,
            |x, y| if is_sun(x, y) { [100.0, 95.0, 80.0] } else { [0.2, 0.2, 0.2] },
            |x, _| (1.0 - (x as f32 / 26.0)).clamp(0.0, 1.0),
        );
        let v1 = make_view(
            1,
            w,
            h,
            |x, _| x >= 6,
            |x, y| if is_sun(x, y) { [100.0, 95.0, 80.0] } else { [0.2, 0.2, 0.2] },
            |x, _| ((x as f32 - 6.0) / 26.0).clamp(0.0, 1.0),
        );
        let cfg = SeamConfig {
            width: w,
            height: h,
            wrap_horizontal_360: false,
            bright_source_luminance: 16.0,
            max_sweeps: 3,
        };
        let labels = compute_multiview_seams(&[v0, v1], &cfg);
        let sun_label = labels[8 * w + 16];
        for y in 5..=11 {
            for x in 13..=19 {
                assert_eq!(
                    labels[y * w + x],
                    sun_label,
                    "Seam cut through bright sun disk at ({x},{y})!"
                );
            }
        }
    }
}
