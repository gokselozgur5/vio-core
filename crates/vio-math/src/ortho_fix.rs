use crate::scalar::finite;
use crate::{Matrix, Scalar, So3, VioError};
use core::ops::{Add, Div, Mul, Neg, Sub};

pub(crate) fn determinant<T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T>>(
    r: [[T; 3]; 3],
) -> T {
    let [[a, b, c], [d, e, f], [g, h, i]] = r;
    a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
}

fn invert<T>(r: [[T; 3]; 3]) -> Result<[[T; 3]; 3], VioError>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let det = finite(determinant(r))?;
    let scale = r.iter().flatten().fold(
        T::ZERO,
        |acc, value| {
            if acc < value.abs() {
                value.abs()
            } else {
                acc
            }
        },
    );
    let floor = (T::EPSILON + T::EPSILON + T::EPSILON) * scale * scale * scale;
    if scale == T::ZERO || det.abs() <= floor {
        return Err(VioError::SingularMatrix);
    }
    inverse_with_det(r, det)
}

/// Divides the adjugate of `r` by `det`. The caller decides which `det` is singular.
pub(crate) fn inverse_with_det<T>(r: [[T; 3]; 3], det: T) -> Result<[[T; 3]; 3], VioError>
where
    T: Scalar + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let [[a, b, c], [d, e, f], [g, h, i]] = r;
    let inv = finite(T::ONE / det)?;
    Ok([
        [
            (e * i - f * h) * inv,
            (c * h - b * i) * inv,
            (b * f - c * e) * inv,
        ],
        [
            (f * g - d * i) * inv,
            (a * i - c * g) * inv,
            (c * d - a * f) * inv,
        ],
        [
            (d * h - e * g) * inv,
            (b * g - a * h) * inv,
            (a * e - b * d) * inv,
        ],
    ])
}

fn gram_error<T>(r: [[T; 3]; 3]) -> Result<T, VioError>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let mut sum = T::ZERO;
    for i in 0..3 {
        for j in 0..3 {
            let dot = finite(r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j])?;
            let expected = if i == j { T::ONE } else { T::ZERO };
            let delta = finite(dot - expected)?;
            sum = finite(sum + delta * delta)?;
        }
    }
    finite(sum.sqrt())
}

impl<T> So3<T>
where
    T: Scalar
        + From<f32>
        + From<u8>
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Neg<Output = T>,
{
    /// Accepts an external matrix whose entries of `R R^T - I` are at most `tolerance`
    /// in magnitude and whose determinant is positive, and restores it to a rotation.
    ///
    /// Returns `NonFiniteInput` for non-finite entries or when the restoration overflows,
    /// and `InvalidParameter` for a bad tolerance or a matrix that is not accepted. A
    /// singular or nearly singular matrix inside the tolerance returns `SingularMatrix`,
    /// and `ConvergenceFailure` is returned if the restoration does not converge.
    pub fn from_measured(matrix: Matrix<T, 3, 3>, tolerance: T) -> Result<Self, VioError> {
        let rows = matrix.into_rows();
        if !rows.iter().flatten().all(|entry| entry.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        if !tolerance.is_finite() || tolerance < T::ZERO {
            return Err(VioError::InvalidParameter);
        }
        for (i, a) in rows.iter().enumerate() {
            for (j, b) in rows.iter().enumerate() {
                let expected = if i == j { T::ONE } else { T::ZERO };
                let delta = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] - expected;
                if !delta.is_finite() || delta.abs() > tolerance {
                    return Err(VioError::InvalidParameter);
                }
            }
        }
        Self::normalize(Matrix::from_rows(rows))
    }

    /// Restores a proper rotation from a drifted 3-by-3 matrix.
    ///
    /// A matrix with a negative determinant is rejected with `VioError::InvalidParameter`.
    pub fn normalize(matrix: Matrix<T, 3, 3>) -> Result<Self, VioError> {
        let mut rows = matrix.into_rows();
        if !rows.iter().flatten().all(|entry| entry.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        let _ = invert(rows)?;
        // The averaging iteration keeps this sign, so no later step can turn a reflection proper.
        if determinant(rows) < T::ZERO {
            return Err(VioError::InvalidParameter);
        }
        if let Ok(rotation) = So3::from_matrix(Matrix::from_rows(rows)) {
            return Ok(rotation);
        }
        let half = T::from(0.5);
        for _ in 0..12 {
            let inv = invert(rows)?;
            rows =
                core::array::from_fn(|i| core::array::from_fn(|j| (rows[i][j] + inv[j][i]) * half));
            if !rows.iter().flatten().all(|entry| entry.is_finite()) {
                return Err(VioError::NonFiniteInput);
            }
            if So3::from_matrix(Matrix::from_rows(rows)).is_ok() {
                break;
            }
        }
        let restored =
            So3::from_matrix(Matrix::from_rows(rows)).map_err(|_| VioError::ConvergenceFailure)?;
        let limit = T::from(1e-12);
        if limit >= T::EPSILON && gram_error(rows)? >= limit {
            return Err(VioError::ConvergenceFailure);
        }
        Ok(restored)
    }
}
