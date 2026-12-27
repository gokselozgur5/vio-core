use crate::{Matrix, Scalar, So3, Vec3, VioError};
use core::ops::{Add, Div, Mul, Neg, Sub};

/// Below this angle (2^-5 rad) the Jacobians use their series, which there is
/// as accurate as the closed form (REQ-014).
const JACOBIAN_SERIES_BELOW: f32 = 0.03125;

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
        if angle < scalar(JACOBIAN_SERIES_BELOW) {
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

    /// Maps a left tangent back to an additive change in the rotation vector.
    ///
    /// Returns `NonFiniteInput` for non-finite vectors or norm overflow.
    /// Returns `SingularMatrix` when the transverse gain is at most one
    /// machine epsilon, including at nonzero multiples of a full turn.
    pub fn left_jacobian_inverse(rotation: &Vec3<T>) -> Result<Matrix<T, 3, 3>, VioError> {
        let (angle, axis) = Self::angle_axis(rotation)?;
        let scalar = <T as From<f32>>::from;
        let half = angle * scalar(0.5);
        if angle < scalar(JACOBIAN_SERIES_BELOW) {
            let q = angle * angle;
            let b = T::ONE / scalar(12.0) + q * (T::ONE / scalar(720.0) + q / scalar(30240.0));
            let vector = rotation.into_rows().map(|[component]| component);
            return Ok(Self::skew_polynomial(vector, -scalar(0.5), b));
        }

        // The half-angle cotangent stays finite across odd multiples of pi.
        let (sin_half, cos_half) = half.sin_cos();
        if sin_half.abs() <= T::EPSILON * half {
            return Err(VioError::SingularMatrix);
        }
        let b = T::ONE - cos_half * (half / sin_half);
        Ok(Self::skew_polynomial(axis, -half, b))
    }

    /// Maps a right tangent back to an additive change in the rotation vector.
    ///
    /// Returns the same errors as [`Self::left_jacobian_inverse`].
    pub fn right_jacobian_inverse(rotation: &Vec3<T>) -> Result<Matrix<T, 3, 3>, VioError> {
        Ok(Self::left_jacobian_inverse(rotation)?.transpose())
    }
}
