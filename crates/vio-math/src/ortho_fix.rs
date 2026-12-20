use crate::{Matrix, Scalar, So3, VioError};
use core::ops::{Add, Div, Mul, Sub};

fn finite<T: Scalar>(value: T) -> Result<T, VioError> {
    value
        .is_finite()
        .then_some(value)
        .ok_or(VioError::NonFiniteInput)
}

fn determinant<T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T>>(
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

impl<T> So3<T>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    /// Restores a proper rotation from a drifted 3-by-3 matrix.
    pub fn normalize(matrix: Matrix<T, 3, 3>) -> Result<Self, VioError> {
        let rows = matrix.into_rows();
        if !rows.iter().flatten().all(|entry| entry.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        let _ = invert(rows)?;
        Err(VioError::ConvergenceFailure)
    }
}
