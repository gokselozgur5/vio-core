use core::ops::{Div, Mul, Sub};

use vio_math::{Cholesky, Scalar, VioError};

use crate::state::KEYFRAME_STATE_DIM;

/// Solves the forward system L x = residual for covariance L L^T.
fn whiten<T, const N: usize>(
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

/// Whitens independent motion and bias blocks in their covariance order.
pub(crate) fn whiten_inertial<T>(
    motion_factor: &Cholesky<T, 9>,
    bias_factor: &Cholesky<T, 6>,
    motion: [vio_math::Vec3<T>; 3],
    bias: [vio_math::Vec3<T>; 2],
) -> Result<[T; KEYFRAME_STATE_DIM], VioError>
where
    T: Scalar + core::ops::Add<Output = T> + Div<Output = T> + Mul<Output = T> + Sub<Output = T>,
{
    let motion = motion.map(|v| v.into_rows());
    let bias = bias.map(|v| v.into_rows());
    let motion = whiten(
        motion_factor,
        core::array::from_fn(|i| motion[i / 3][i % 3][0]),
    )?;
    let bias = whiten(bias_factor, core::array::from_fn(|i| bias[i / 3][i % 3][0]))?;
    let mut residual = [T::ZERO; KEYFRAME_STATE_DIM];
    residual[..9].copy_from_slice(&motion);
    residual[9..].copy_from_slice(&bias);
    Ok(residual)
}
