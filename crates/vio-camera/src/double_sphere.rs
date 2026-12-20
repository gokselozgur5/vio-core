use core::ops::{Add, Div, Mul, Sub};

use vio_math::{checked_sqrt, Scalar, VioError};

use crate::Pinhole;

/// Omnidirectional camera with double-sphere parameters `xi` and `alpha`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DoubleSphere<T: Scalar> {
    intrinsics: Pinhole<T>,
    xi: T,
    alpha: T,
    w2: T,
}

impl<T> DoubleSphere<T>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    /// Constructs a camera from finite `[fx, fy, cx, cy]`, `xi`, and `alpha` in `[0, 1]`.
    pub fn new(intrinsics: [T; 4], xi: T, alpha: T) -> Result<Self, VioError> {
        let [fx, fy, cx, cy] = intrinsics;
        let intrinsics = Pinhole::new(fx, fy, cx, cy)?;
        if !xi.is_finite() || !alpha.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        if alpha < T::ZERO || alpha > T::ONE {
            return Err(VioError::InvalidParameter);
        }
        let two = T::ONE + T::ONE;
        let w1 = if alpha + alpha <= T::ONE {
            alpha / (T::ONE - alpha)
        } else {
            (T::ONE - alpha) / alpha
        };
        let w2 = (w1 + xi) / checked_sqrt(two * w1 * xi + xi * xi + T::ONE)?;
        if !w1.is_finite() || !w2.is_finite() {
            return Err(VioError::InvalidParameter);
        }
        Ok(Self {
            intrinsics,
            xi,
            alpha,
            w2,
        })
    }
}
