use crate::{Matrix, Scalar, So3, Vec3, VioError};
use core::ops::{Add, Div, Mul, Neg, Sub};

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
    /// Maps an additive change in the rotation vector to a left tangent.
    ///
    /// To first order, `Exp(phi + delta) = Exp(J_l(phi) * delta) * Exp(phi)`.
    /// Returns `NonFiniteInput` for non-finite vectors or norm overflow.
    pub fn left_jacobian(rotation: &Vec3<T>) -> Result<Matrix<T, 3, 3>, VioError> {
        let (angle, axis) = Self::angle_axis(rotation)?;
        let scalar = <T as From<f32>>::from;
        let half = angle * scalar(0.5);
        if angle < scalar(0.125) {
            // Fourth-order coefficients in the unnormalized rotation vector.
            let q = angle * angle;
            let a = scalar(0.5) + q * (q / scalar(720.0) - T::ONE / scalar(24.0));
            let b = T::ONE / scalar(6.0) + q * (q / scalar(5040.0) - T::ONE / scalar(120.0));
            let vector = rotation.into_rows().map(|[component]| component);
            return Ok(Self::skew_polynomial(vector, a, b));
        }

        // Use the unit axis so the skew powers cannot overflow.
        let sin_half = half.sin_cos().0;
        let a = sin_half * (sin_half / half);
        let b = T::ONE - angle.sin_cos().0 / angle;
        Ok(Self::skew_polynomial(axis, a, b))
    }

    /// Maps an additive change in the rotation vector to a right tangent.
    ///
    /// To first order, `Exp(phi + delta) = Exp(phi) * Exp(J_r(phi) * delta)`.
    /// Returns `NonFiniteInput` for non-finite vectors or norm overflow.
    pub fn right_jacobian(rotation: &Vec3<T>) -> Result<Matrix<T, 3, 3>, VioError> {
        Ok(Self::left_jacobian(rotation)?.transpose())
    }
}
