use core::ops::{Add, Div, Mul, Neg, Sub};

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

impl<T> KannalaBrandt<T>
where
    T: Scalar
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Neg<Output = T>,
{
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
        if max_theta <= T::ZERO
            || max_theta >= T::ZERO.atan2(-T::ONE)
            || !derivative.into_iter().all(Scalar::is_finite)
            || !Self::positive_derivative(derivative, T::ZERO, square + square * T::EPSILON, 16)
        {
            return Err(VioError::InvalidParameter);
        }
        Ok(Self {
            intrinsics,
            coefficients,
            max_theta,
        })
    }

    // Bound the derivative by interval Horner evaluation in theta squared.
    // Subdivide only where the lower bound is inconclusive.
    fn positive_derivative(coefficients: [T; 4], lo: T, hi: T, depth: u8) -> bool {
        let lower = coefficients.into_iter().rev().fold(T::ZERO, |bound, k| {
            let sum = bound + k;
            let sum = sum - (sum.abs() + k.abs()) * (T::EPSILON + T::EPSILON);
            let product = sum * if sum < T::ZERO { hi } else { lo };
            product - (product.abs() + T::ONE) * T::EPSILON
        });
        if !lower.is_finite() || depth == 0 {
            return false;
        }
        if T::ONE + lower > T::EPSILON {
            return true;
        }
        let middle = lo + (hi - lo) / (T::ONE + T::ONE);
        middle > lo
            && middle < hi
            && Self::positive_derivative(coefficients, lo, middle, depth - 1)
            && Self::positive_derivative(coefficients, middle, hi, depth - 1)
    }
}
