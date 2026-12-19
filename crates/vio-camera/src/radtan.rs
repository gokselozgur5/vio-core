use core::ops::{Add, Mul};

use vio_math::{Scalar, VioError};

/// Brown-Conrady distortion of normalized camera coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadTan<T: Scalar> {
    coefficients: [T; 4],
}

impl<T: Scalar> RadTan<T> {
    /// Constructs distortion from finite coefficients in order `[k1, k2, p1, p2]`.
    ///
    /// The model omits higher radial orders, rational radial terms, thin-prism
    /// terms, and sensor tilt.
    pub fn new(coefficients: [T; 4]) -> Result<Self, VioError> {
        if !coefficients.into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(Self { coefficients })
    }
}

impl<T: Scalar + Add<Output = T> + Mul<Output = T>> RadTan<T> {
    /// Applies distortion to finite normalized coordinates.
    pub fn distort(&self, [x, y]: [T; 2]) -> Result<[T; 2], VioError> {
        if ![x, y].into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        if self.coefficients == [T::ZERO; 4] {
            return Ok([x, y]);
        }
        let [k1, k2, p1, p2] = self.coefficients;
        let two = T::ONE + T::ONE;
        let r2 = x * x + y * y;
        let radial = T::ONE + r2 * (k1 + r2 * k2);
        let distorted = [
            x * radial + two * p1 * x * y + p2 * (r2 + two * x * x),
            y * radial + p1 * (r2 + two * y * y) + two * p2 * x * y,
        ];
        if !distorted.into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(distorted)
    }
}
