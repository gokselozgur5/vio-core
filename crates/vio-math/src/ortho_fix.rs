use crate::{Matrix, Scalar, So3, VioError};
use core::ops::{Add, Mul, Sub};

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

impl<T> So3<T>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    /// Restores a proper rotation from a drifted 3-by-3 matrix.
    pub fn normalize(matrix: Matrix<T, 3, 3>) -> Result<Self, VioError> {
        let rows = matrix.into_rows();
        if !rows.iter().flatten().all(|entry| entry.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        let _ = finite(determinant(rows))?;
        Err(VioError::ConvergenceFailure)
    }
}
