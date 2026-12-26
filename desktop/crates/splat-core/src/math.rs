//! Shared math helpers retained for `spv1` and `ply_import`.

const MIN_DEPTH: f32 = 1e-4;

pub(crate) fn percentile_f64(vals: &[f32], q: f64) -> f64 {
    let mut finite: Vec<f64> = vals
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f64::from)
        .collect();
    if finite.is_empty() {
        return f64::from(MIN_DEPTH);
    }
    let n = finite.len();
    let pos = (q / 100.0) * (n - 1) as f64;
    let lo_idx = pos.floor() as usize;
    let hi_idx = pos.ceil() as usize;
    let frac = pos - lo_idx as f64;
    let (_, lo_val_ref, right) = finite.select_nth_unstable_by(lo_idx, f64::total_cmp);
    let lo_val = *lo_val_ref;
    if hi_idx == lo_idx {
        lo_val
    } else {
        let hi_val = right
            .iter()
            .copied()
            .min_by(f64::total_cmp)
            .unwrap_or(lo_val);
        lo_val * (1.0 - frac) + hi_val * frac
    }
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3_f64(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let n = norm3(v);
    if n.is_finite() && n > 1e-12 {
        [v[0] / n, v[1] / n, v[2] / n]
    } else {
        fallback
    }
}

/// One-sided Hestenes-Jacobi SVD for a 3x3 matrix `M = U * diag(s) * V^T`,
/// returning descending `(s, U)` with `det(U) = +1`.
pub(crate) fn svd_3x3(m: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut cols = [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ];

    for _ in 0..24 {
        let mut converged = true;
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let alpha = dot3(cols[p], cols[p]);
            let beta = dot3(cols[q], cols[q]);
            let gamma = dot3(cols[p], cols[q]);
            let thresh = 1e-15 * (alpha * beta).sqrt();
            if gamma.abs() <= thresh {
                continue;
            }
            converged = false;
            let zeta = (beta - alpha) / (2.0 * gamma);
            let t = if zeta >= 0.0 {
                1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
            } else {
                -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = c * t;

            let ap = cols[p];
            let aq = cols[q];
            for r in 0..3 {
                cols[p][r] = c * ap[r] - s * aq[r];
                cols[q][r] = s * ap[r] + c * aq[r];
            }
        }
        if converged {
            break;
        }
    }

    let mut pairs = [
        (norm3(cols[0]), cols[0]),
        (norm3(cols[1]), cols[1]),
        (norm3(cols[2]), cols[2]),
    ];
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let s = [pairs[0].0, pairs[1].0, pairs[2].0];
    if s[0] <= 1e-15 {
        return (
            [0.0, 0.0, 0.0],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        );
    }

    let u0 = normalize3_f64(pairs[0].1, [1.0, 0.0, 0.0]);
    let u1_raw = if s[1] > 1e-15 {
        let proj = dot3(pairs[1].1, u0);
        [
            pairs[1].1[0] - proj * u0[0],
            pairs[1].1[1] - proj * u0[1],
            pairs[1].1[2] - proj * u0[2],
        ]
    } else {
        let ref_ax = if u0[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        cross3(ref_ax, u0)
    };
    let u1 = normalize3_f64(u1_raw, {
        let ref_ax = if u0[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        normalize3_f64(cross3(ref_ax, u0), [0.0, 1.0, 0.0])
    });
    // u2 = u0 x u1 ensures exact right-handed basis (det(U) = +1),
    // matching torch SVD + `if det(U) < 0: U[:, -1] *= -1`.
    let u2 = normalize3_f64(cross3(u0, u1), [0.0, 0.0, 1.0]);

    let u_mat = [
        [u0[0], u1[0], u2[0]],
        [u0[1], u1[1], u2[1]],
        [u0[2], u1[2], u2[2]],
    ];
    (s, u_mat)
}

/// Convert a `(w, x, y, z)` quaternion to a `3x3` rotation matrix in `f64`.
pub(crate) fn rot_from_quat_f64(q: [f32; 4]) -> [[f64; 3]; 3] {
    let q0 = f64::from(q[0]);
    let q1 = f64::from(q[1]);
    let q2 = f64::from(q[2]);
    let q3 = f64::from(q[3]);
    let norm = (q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3).sqrt();
    let (w, x, y, z) = if norm.is_finite() && norm > 1e-8 {
        (q0 / norm, q1 / norm, q2 / norm, q3 / norm)
    } else {
        (1.0, 0.0, 0.0, 0.0)
    };
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Convert a `3x3` proper rotation matrix into a unit `(w, x, y, z)` quaternion.
pub(crate) fn quat_from_rot_f64(r: [[f64; 3]; 3]) -> [f32; 4] {
    let trace = r[0][0] + r[1][1] + r[2][2];
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [
            0.25 * s,
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
        ]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        [
            (r[2][1] - r[1][2]) / s,
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
        ]
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        [
            (r[0][2] - r[2][0]) / s,
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
        ]
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        [
            (r[1][0] - r[0][1]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
        ]
    };
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n.is_finite() && n > 1e-12 {
        [
            (q[0] / n) as f32,
            (q[1] / n) as f32,
            (q[2] / n) as f32,
            (q[3] / n) as f32,
        ]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_svd_3x3_and_quat_roundtrip_covariance() {
        let m = [[0.4, -0.15, 0.02], [0.1, 0.35, -0.05], [-0.03, 0.08, 0.25]];
        let (s, u) = svd_3x3(m);
        assert!(s[0] >= s[1] && s[1] >= s[2] && s[2] > 0.0);
        let q = quat_from_rot_f64(u);
        let r_back = rot_from_quat_f64(q);

        // Verify M @ M^T == R_back @ diag(s^2) @ R_back^T.
        for i in 0..3 {
            for j in 0..3 {
                let mmt = m[i][0] * m[j][0] + m[i][1] * m[j][1] + m[i][2] * m[j][2];
                let rsr = r_back[i][0] * s[0] * s[0] * r_back[j][0]
                    + r_back[i][1] * s[1] * s[1] * r_back[j][1]
                    + r_back[i][2] * s[2] * s[2] * r_back[j][2];
                assert!(
                    (mmt - rsr).abs() < 1e-5,
                    "cov mismatch ({i},{j}): {mmt} vs {rsr}"
                );
            }
        }
    }
}
