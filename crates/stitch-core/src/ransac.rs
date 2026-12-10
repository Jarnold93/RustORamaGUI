//! 2-point Spherical RANSAC via Wahba's problem (3x3 SVD Kabsch/Umeyama on S^2 bearing rays)
//! and Maximum-Inlier-Weight Spanning Tree (MST) global rotation initialization.

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};

/// Result of pairwise spherical RANSAC rotation estimation.
#[derive(Debug, Clone)]
pub struct PairwiseRotation {
    pub view_a: usize,
    pub view_b: usize,
    /// Relative rotation `R_ab` such that `ray_b ≈ R_ab * ray_a` (equivalently `R_b^T * R_a`).
    pub rot_a_to_b: UnitQuaternion<f64>,
    /// Indices into the input match slice that survived geometric verification.
    pub inlier_indices: Vec<usize>,
}

/// Solves Wahba's problem: finds `R in SO(3)` minimizing `sum || b_i - R * a_i ||^2`.
pub fn solve_wahba_kabsch(rays_a: &[Vector3<f64>], rays_b: &[Vector3<f64>]) -> Option<UnitQuaternion<f64>> {
    if rays_a.len() < 2 || rays_a.len() != rays_b.len() {
        return None;
    }
    let mut h = Matrix3::<f64>::zeros();
    for (a, b) in rays_a.iter().zip(rays_b) {
        h += b * a.transpose();
    }
    let svd = h.svd(true, true);
    let u = svd.u?;
    let v_t = svd.v_t?;
    let mut r = u * v_t;
    if r.determinant() < 0.0 {
        let mut d = Matrix3::identity();
        d[(2, 2)] = -1.0;
        r = u * d * v_t;
    }
    Some(UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r)))
}

/// Minimal 2-ray exact rotation solver: maps `(a0, a1) -> (b0, b1)` on S^2 via orthonormal triads.
fn solve_2pt_spherical(
    a0: &Vector3<f64>,
    a1: &Vector3<f64>,
    b0: &Vector3<f64>,
    b1: &Vector3<f64>,
) -> Option<UnitQuaternion<f64>> {
    let cross_a = a0.cross(a1);
    let cross_b = b0.cross(b1);
    if cross_a.norm() < 1e-4 || cross_b.norm() < 1e-4 {
        return None;
    }
    // Reject pairs whose inter-ray angle disagrees by > ~8 degrees
    if (a0.dot(a1) - b0.dot(b1)).abs() > 0.15 {
        return None;
    }
    let ea2 = cross_a.normalize();
    let ea1 = ea2.cross(a0).normalize();
    let eb2 = cross_b.normalize();
    let eb1 = eb2.cross(b0).normalize();

    let ma = Matrix3::from_columns(&[*a0, ea1, ea2]);
    let mb = Matrix3::from_columns(&[*b0, eb1, eb2]);
    let r = mb * ma.transpose();
    Some(UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r)))
}

/// Runs deterministic 2-point Spherical RANSAC on unit bearing ray correspondences `(ray_a, ray_b)`.
/// `angular_thresh_rad`: maximum angular error (e.g. `0.015` rad ≈ 0.85°).
pub fn estimate_relative_rotation_ransac(
    view_a: usize,
    view_b: usize,
    rays_a: &[Vector3<f64>],
    rays_b: &[Vector3<f64>],
    angular_thresh_rad: f64,
    max_iters: usize,
) -> Option<PairwiseRotation> {
    let n = rays_a.len();
    if n < 6 || rays_b.len() != n {
        return None;
    }

    let cos_thresh = angular_thresh_rad.cos();
    let mut best_inliers: Vec<usize> = Vec::new();
    let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15 ^ ((view_a as u64) << 32) ^ (view_b as u64);

    let next_idx = |state: &mut u64, bound: usize| -> usize {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state as usize) % bound
    };

    for _ in 0..max_iters {
        let i0 = next_idx(&mut rng_state, n);
        let mut i1 = next_idx(&mut rng_state, n);
        if i1 == i0 {
            i1 = (i0 + 1) % n;
        }
        let Some(q) = solve_2pt_spherical(&rays_a[i0], &rays_a[i1], &rays_b[i0], &rays_b[i1]) else {
            continue;
        };
        let r = q.to_rotation_matrix().into_inner();
        let mut count = 0usize;
        for k in 0..n {
            if (r * rays_a[k]).dot(&rays_b[k]) >= cos_thresh {
                count += 1;
            }
        }
        if count > best_inliers.len() {
            best_inliers.clear();
            for k in 0..n {
                if (r * rays_a[k]).dot(&rays_b[k]) >= cos_thresh {
                    best_inliers.push(k);
                }
            }
        }
    }

    if best_inliers.len() < 6 {
        return None;
    }

    // Refine final SO(3) rotation using all inliers via full Kabsch SVD
    let in_a: Vec<Vector3<f64>> = best_inliers.iter().map(|&k| rays_a[k]).collect();
    let in_b: Vec<Vector3<f64>> = best_inliers.iter().map(|&k| rays_b[k]).collect();
    let refined_q = solve_wahba_kabsch(&in_a, &in_b)?;

    // Recompute final inliers with refined rotation
    let r = refined_q.to_rotation_matrix().into_inner();
    let final_inliers: Vec<usize> = (0..n)
        .filter(|&k| (r * rays_a[k]).dot(&rays_b[k]) >= cos_thresh)
        .collect();
    if final_inliers.len() < 6 {
        return None;
    }

    Some(PairwiseRotation {
        view_a,
        view_b,
        rot_a_to_b: refined_q,
        inlier_indices: final_inliers,
    })
}

/// Initializes global `cam_to_world` rotations for `num_views` via a Maximum-Inlier-Weight Spanning Tree.
/// Returns `(poses, connected_flags)` where `poses[v]` is `cam_to_world` for view `v`.
pub fn initialize_global_poses_mst(
    num_views: usize,
    pairs: &[PairwiseRotation],
) -> (Vec<UnitQuaternion<f64>>, Vec<bool>) {
    let mut poses = vec![UnitQuaternion::identity(); num_views];
    let mut visited = vec![false; num_views];
    if num_views == 0 {
        return (poses, visited);
    }

    // Pick anchor view 0 (or view with highest total inlier degree if view 0 is isolated)
    let mut degree = vec![0usize; num_views];
    for p in pairs {
        degree[p.view_a] += p.inlier_indices.len();
        degree[p.view_b] += p.inlier_indices.len();
    }
    let root = if degree[0] > 0 {
        0
    } else {
        degree
            .iter()
            .enumerate()
            .max_by_key(|&(_, d)| d)
            .map(|(i, _)| i)
            .unwrap_or(0)
    };

    visited[root] = true;

    // Prim's maximum-weight spanning tree:
    // Recall `ray_b = R_ab * ray_a` and `ray_world = R_a * ray_a = R_b * ray_b`,
    // therefore `R_b = R_a * R_ab^{-1}` and `R_a = R_b * R_ab`.
    loop {
        let mut best_edge: Option<(usize, usize, UnitQuaternion<f64>, usize)> = None;
        for p in pairs {
            let w = p.inlier_indices.len();
            if visited[p.view_a] && !visited[p.view_b] {
                if best_edge.as_ref().is_none_or(|e| w > e.3) {
                    best_edge = Some((p.view_a, p.view_b, p.rot_a_to_b.inverse(), w));
                }
            } else if visited[p.view_b] && !visited[p.view_a] {
                if best_edge.as_ref().is_none_or(|e| w > e.3) {
                    best_edge = Some((p.view_b, p.view_a, p.rot_a_to_b, w));
                }
            }
        }
        let Some((from, to, rel_cam_to_cam, _)) = best_edge else {
            break;
        };
        poses[to] = poses[from] * rel_cam_to_cam;
        visited[to] = true;
    }

    (poses, visited)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spherical_ransac_with_outliers_and_mst() {
        let true_rot = UnitQuaternion::from_euler_angles(0.05, 0.35, -0.04);
        let mut rays_a = Vec::new();
        let mut rays_b = Vec::new();

        // 40 clean correspondences
        for i in 0..40 {
            let x = ((i as f64) * 0.73).sin() * 0.4;
            let y = ((i as f64) * 1.19).cos() * 0.3;
            let a = Vector3::new(x, y, 1.0).normalize();
            let b = true_rot * a;
            rays_a.push(a);
            rays_b.push(b);
        }
        // 25 gross outliers
        for i in 0..25 {
            let a = Vector3::new((i as f64).sin(), (i as f64).cos(), 0.5).normalize();
            let b = Vector3::new(-(i as f64).cos(), 0.3, -0.7).normalize();
            rays_a.push(a);
            rays_b.push(b);
        }

        let res = estimate_relative_rotation_ransac(0, 1, &rays_a, &rays_b, 0.01, 200)
            .expect("RANSAC failed");
        assert_eq!(res.inlier_indices.len(), 40);
        let angle_err = res.rot_a_to_b.angle_to(&true_rot);
        assert!(angle_err < 1e-6, "angle_err={angle_err:e}");

        let (poses, connected) = initialize_global_poses_mst(2, &[res]);
        assert!(connected[0] && connected[1]);
        // R_1 = R_0 * R_01^{-1} = true_rot^{-1}
        assert!(poses[1].angle_to(&true_rot.inverse()) < 1e-6);
    }
}
