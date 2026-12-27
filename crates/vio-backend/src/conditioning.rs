use crate::NormalEquations;
use vio_math::{Matrix, Scalar, VioError};

fn rotate<const N: usize>(a: &mut [[f64; N]; N], basis: &mut [[f64; N]; N], p: usize, q: usize) {
    let (pp, pq, qq) = (a[p][p], a[p][q], a[q][q]);
    let scale = pp.abs().max(pq.abs()).max(qq.abs());
    // Tangent form of the rotation angle. The caller orders p and q, so d is
    // not negative. Equal diagonals give t of magnitude exactly one.
    let d = pp / scale - qq / scale;
    let e = 2.0 * (pq / scale);
    let t = e / (d + Scalar::sqrt(d * d + e * e));
    let c = 1.0 / Scalar::sqrt(1.0 + t * t);
    let s = t * c;
    let pair = |x, y| (c * x + s * y, c * y - s * x);
    for (i, vector) in basis.iter_mut().enumerate() {
        (vector[p], vector[q]) = pair(vector[p], vector[q]);
        if i != p && i != q {
            let (left, right) = pair(a[i][p], a[i][q]);
            a[i][p] = left;
            a[p][i] = left;
            a[i][q] = right;
            a[q][i] = right;
        }
    }
    // Using t directly keeps an exact zero mode from turning positive.
    let shift = t * pq;
    a[p][p] = pp + shift;
    a[q][q] = qq - shift;
    a[p][q] = 0.0;
    a[q][p] = 0.0;
}

// The Schur complement provides a finite, exactly symmetric input.
pub(crate) fn clamp_spectrum<const N: usize>(
    quadratic: &mut NormalEquations<N>,
) -> Result<(), VioError> {
    let mut a = quadratic.hessian;
    let mut basis = Matrix::<f64, N, N>::identity().into_rows();
    // Cyclic Jacobi sweeps avoid searching the full matrix for each rotation.
    for _ in 0..64 {
        let mut rotated = false;
        for p in 0..N {
            for q in p + 1..N {
                let tolerance = f64::EPSILON * a[p][p].abs().max(a[q][q].abs());
                if a[p][q].abs() > tolerance {
                    let (p, q) = if a[p][p] >= a[q][q] { (p, q) } else { (q, p) };
                    rotate(&mut a, &mut basis, p, q);
                    rotated = true;
                }
            }
        }
        if !a.iter().flatten().all(|x| x.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        if !rotated {
            let conditioned = core::array::from_fn(|i| {
                core::array::from_fn(|j| {
                    let (i, j) = (i.min(j), i.max(j));
                    (0..N)
                        .map(|k| basis[i][k] * basis[j][k] * a[k][k].max(0.0))
                        .sum::<f64>()
                })
            });
            // Use the same positive eigenspace for curvature and gradient.
            if (0..N).any(|k| a[k][k] <= 0.0) {
                let projected: [f64; N] = core::array::from_fn(|k| {
                    if a[k][k] <= 0.0 {
                        return 0.0;
                    }
                    basis
                        .iter()
                        .zip(quadratic.gradient)
                        .map(|(row, g)| row[k] * g)
                        .sum()
                });
                quadratic.gradient =
                    basis.map(|row| row.into_iter().zip(projected).map(|(v, g)| v * g).sum());
            }
            quadratic.hessian = conditioned;
            return quadratic.validate_finite();
        }
    }
    Err(VioError::ConvergenceFailure)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clamped(off: f64, gradient: [f64; 2]) -> NormalEquations<2> {
        let mut system = NormalEquations {
            cost: 0.0,
            gradient,
            hessian: [[1.0, off], [off, 1.0]],
        };
        clamp_spectrum(&mut system).unwrap();
        system
    }

    fn assert_close(actual: &[f64], expected: f64) {
        assert!(actual.iter().all(|x| (x - expected).abs() < 1e-14));
    }

    #[test]
    fn negative_mode_of_equal_diagonals_is_clamped() {
        let system = clamped(2.0, [0.0; 2]);
        assert_close(system.hessian.as_flattened(), 1.5);
    }

    #[test]
    fn zero_mode_of_equal_diagonals_drops_its_gradient() {
        let system = clamped(1.0, [1.0, 0.0]);
        assert_close(system.hessian.as_flattened(), 1.0);
        assert_close(&system.gradient, 0.5);
    }

    fn assert_unchanged(off: f64, gradient: [f64; 2]) {
        let system = clamped(off, gradient);
        let hessian = [[1.0, off], [off, 1.0]];
        assert_eq!(system.hessian, hessian);
        assert_eq!(system.gradient, gradient);
    }

    #[test]
    fn positive_definite_system_stays_bit_for_bit() {
        assert_unchanged(0.3, [1.0, -0.7]);
    }

    #[test]
    fn gradient_inside_the_range_stays_bit_for_bit() {
        assert_unchanged(1.0, [1.0, 1.0]);
    }
}
