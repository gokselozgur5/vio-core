use core::ops::{Add, Mul, Neg};

use crate::Pinhole;
use vio_math::{Scalar, VioError};

/// Angular camera with radial map `theta * (1 + k1*theta^2 + k2*theta^4
/// + k3*theta^6 + k4*theta^8)` on the closed interval `[0, max_theta]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KannalaBrandt<T: Scalar> {
    intrinsics: Pinhole<T>,
    coefficients: [T; 4],
    max_theta: T,
}

impl<T: Scalar + Mul<Output = T> + Add<Output = T> + Neg<Output = T>> KannalaBrandt<T> {
    /// Constructs a camera with a certified positive radial derivative.
    pub fn new(intrinsics: [T; 4], coefficients: [T; 4], max_theta: T) -> Result<Self, VioError> {
        let [fx, fy, cx, cy] = intrinsics;
        let intrinsics = Pinhole::new(fx, fy, cx, cy)?;
        if !max_theta.is_finite() || !coefficients.into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        let two = T::ONE + T::ONE;
        let mut order = T::ONE;
        let derivative = coefficients.map(|k| {
            order = order + two;
            order * k
        });
        let square = max_theta * max_theta;
        let bound = derivative
            .into_iter()
            .rev()
            .fold(T::ZERO, |sum, k| square * (sum + k.abs()));
        if max_theta <= T::ZERO
            || max_theta >= T::ZERO.atan2(-T::ONE)
            || !derivative.into_iter().all(Scalar::is_finite)
            || bound >= T::ONE
        {
            return Err(VioError::InvalidParameter);
        }
        Ok(Self {
            intrinsics,
            coefficients,
            max_theta,
        })
    }
}
