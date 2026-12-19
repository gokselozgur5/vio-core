use core::ops::{Div, Mul, Sub};

use vio_math::{Cholesky, Scalar, VioError};

/// Solves the forward system L x = residual for covariance L L^T.
pub(crate) fn whiten<T, const N: usize>(
    factor: &Cholesky<T, N>,
    mut residual: [T; N],
) -> Result<[T; N], VioError>
where
    T: Scalar + core::ops::Add<Output = T> + Div<Output = T> + Mul<Output = T> + Sub<Output = T>,
{
    for (i, row) in factor.lower().into_rows().iter().enumerate() {
        let (previous, current) = residual.split_at_mut(i);
        let mut value = current[0];
        for (&coefficient, &solved) in row.iter().zip(previous.iter()) {
            value = value - coefficient * solved;
        }
        let value = value / row[i];
        if !value.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        current[0] = value;
    }
    Ok(residual)
}
