use crate::{Matrix, Scalar};
use core::ops::{Add, Div, Mul, Neg, Sub};

/// A three-dimensional rotation acting on column vectors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct So3<T: Scalar> {
    mat: Matrix<T, 3, 3>,
}

impl<T: Scalar> So3<T> {
    /// Returns the rotation matrix.
    pub fn matrix(&self) -> Matrix<T, 3, 3> {
        self.mat
    }
}

impl<T: Scalar + From<u8>> So3<T> {
    /// Returns the identity rotation.
    pub fn identity() -> Self {
        Self {
            mat: Matrix::identity(),
        }
    }
}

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
    /// Maps a rotation vector in radians to a rotation.
    /// Apply a right perturbation by multiplying the current rotation by this matrix on the right.
    /// Returns [`crate::VioError::NonFiniteInput`] for non-finite components or norm overflow.
    pub fn exp(rotation: &crate::Vec3<T>) -> Result<Self, crate::VioError> {
        use crate::VioError;
        let [[x], [y], [z]] = rotation.into_rows();
        if ![x, y, z].into_iter().all(T::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        let scale = [x.abs(), y.abs(), z.abs()]
            .into_iter()
            .fold(T::ZERO, |a, b| if a < b { b } else { a });
        if scale == T::ZERO {
            return Ok(Self::identity());
        }
        let [u, v, w] = [x, y, z].map(|component| component / scale);
        let scaled_norm = (u * u + v * v + w * w).sqrt();
        let angle = scale * scaled_norm;
        if !angle.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        let scalar = <T as From<f32>>::from;
        let (axis, a, b) = if angle < T::ONE / scalar(10_000_000.0) {
            // Fourth-order series for sin(angle)/angle and (1 - cos(angle))/angle².
            let q = angle * angle;
            (
                [x, y, z],
                T::ONE + q * (q / scalar(120.0) - T::ONE / scalar(6.0)),
                scalar(0.5) + q * (q / scalar(720.0) - T::ONE / scalar(24.0)),
            )
        } else {
            // Use the half-angle identity to avoid cancellation near zero.
            let half_sin = (angle * scalar(0.5)).sin_cos().0;
            (
                [u, v, w].map(|component| component / scaled_norm),
                angle.sin_cos().0,
                scalar(2.0) * half_sin * half_sin,
            )
        };
        let [x, y, z] = axis;
        let skew = [[T::ZERO, -z, y], [z, T::ZERO, -x], [-y, x, T::ZERO]];
        let squared = x * x + y * y + z * z;
        let mat = Matrix::from_rows(core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                let identity = if i == j { T::ONE } else { T::ZERO };
                identity + a * skew[i][j] + b * (axis[i] * axis[j] - identity * squared)
            })
        }));
        Ok(Self { mat })
    }
}
