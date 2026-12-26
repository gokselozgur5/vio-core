use crate::{Matrix, Scalar};
use core::any::Any;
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
    /// Constructs a rotation from a matrix with orthonormal rows and determinant +1.
    ///
    /// The row dot products and determinant must agree with their ideal values
    /// within 32 machine epsilons. Returns `NonFiniteInput` for non-finite entries
    /// and `InvalidParameter` for finite matrices outside this tolerance.
    pub fn from_matrix(mat: Matrix<T, 3, 3>) -> Result<Self, crate::VioError> {
        use crate::VioError;
        let rows = mat.into_rows();
        if !rows.iter().flatten().all(|entry| entry.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        let tolerance = <T as From<u8>>::from(32) * T::EPSILON;
        let dot = |a: [T; 3], b: [T; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        for (i, &row) in rows.iter().enumerate() {
            for (j, &other) in rows[..=i].iter().enumerate() {
                let expected = if i == j { T::ONE } else { T::ZERO };
                let residual = (dot(row, other) - expected).abs();
                if !residual.is_finite() || residual > tolerance {
                    return Err(VioError::InvalidParameter);
                }
            }
        }
        let [a, b, c] = rows;
        let determinant = dot(
            a,
            [
                b[1] * c[2] - b[2] * c[1],
                b[2] * c[0] - b[0] * c[2],
                b[0] * c[1] - b[1] * c[0],
            ],
        );
        if (determinant - T::ONE).abs() > tolerance {
            return Err(VioError::InvalidParameter);
        }
        Ok(Self { mat })
    }

    /// Maps a rotation vector in radians to a rotation.
    /// Apply a right perturbation by multiplying the current rotation by this matrix on the right.
    /// Returns [`crate::VioError::NonFiniteInput`] for non-finite components or norm overflow.
    pub fn exp(rotation: &crate::Vec3<T>) -> Result<Self, crate::VioError> {
        let (angle, axis) = Self::angle_axis(rotation)?;
        if angle == T::ZERO {
            return Ok(Self::identity());
        }
        let scalar = <T as From<f32>>::from;
        let (axis, a, b) = if angle < T::ONE / scalar(10_000_000.0) {
            // Fourth-order series for sin(angle)/angle and (1 - cos(angle))/angle².
            let q = angle * angle;
            (
                rotation.into_rows().map(|[component]| component),
                T::ONE + q * (q / scalar(120.0) - T::ONE / scalar(6.0)),
                scalar(0.5) + q * (q / scalar(720.0) - T::ONE / scalar(24.0)),
            )
        } else {
            // Use the half-angle identity to avoid cancellation near zero.
            let half_sin = (angle * scalar(0.5)).sin_cos().0;
            (axis, angle.sin_cos().0, scalar(2.0) * half_sin * half_sin)
        };
        Ok(Self {
            mat: Self::skew_polynomial(axis, a, b),
        })
    }

    pub(crate) fn skew_polynomial(axis: [T; 3], a: T, b: T) -> Matrix<T, 3, 3> {
        let [x, y, z] = axis;
        let skew = [[T::ZERO, -z, y], [z, T::ZERO, -x], [-y, x, T::ZERO]];
        let squared = x * x + y * y + z * z;
        Matrix::from_rows(core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                let identity = if i == j { T::ONE } else { T::ZERO };
                identity + a * skew[i][j] + b * (axis[i] * axis[j] - identity * squared)
            })
        }))
    }
    pub(crate) fn angle_axis(rotation: &crate::Vec3<T>) -> Result<(T, [T; 3]), crate::VioError> {
        use crate::VioError;
        let [[x], [y], [z]] = rotation.into_rows();
        if ![x, y, z].into_iter().all(T::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        let scale = [x.abs(), y.abs(), z.abs()]
            .into_iter()
            .fold(T::ZERO, |a, b| if a < b { b } else { a });
        if scale == T::ZERO {
            return Ok((T::ZERO, [x, y, z]));
        }
        let [u, v, w] = [x, y, z].map(|component| component / scale);
        let scaled_norm = (u * u + v * v + w * w).sqrt();
        let angle = scale * scaled_norm;
        if !angle.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        Ok((angle, [u, v, w].map(|component| component / scaled_norm)))
    }
}

impl<T: Scalar> So3<T> {
    /// Returns the inverse rotation.
    pub fn inverse(&self) -> Self {
        Self {
            mat: self.mat.transpose(),
        }
    }
}

impl<T: Scalar + Add<Output = T> + Mul<Output = T>> So3<T> {
    /// Composes rotations, applying the right-hand rotation first.
    /// The product is re-orthonormalized so that rounding drift does not accumulate.
    pub fn compose(&self, rhs: &Self) -> Result<Self, crate::VioError> {
        let mut rows = self.apply(&rhs.mat)?.into_rows();
        reorthonormalize(&mut rows);
        Ok(Self {
            mat: Matrix::from_rows(rows),
        })
    }

    /// Rotates a column vector, rejecting non-finite input or overflow.
    pub fn act(&self, vector: &crate::Vec3<T>) -> Result<crate::Vec3<T>, crate::VioError> {
        self.apply(vector)
    }

    fn apply<const C: usize>(
        &self,
        rhs: &Matrix<T, 3, C>,
    ) -> Result<Matrix<T, 3, C>, crate::VioError> {
        checked_apply(&self.mat, rhs)
    }
}

// Dispatch on the concrete scalar: the generic bounds of `compose` offer no subtraction.
fn reorthonormalize<T: Scalar>(rows: &mut [[T; 3]; 3]) {
    let rows: &mut dyn Any = rows;
    if let Some(rows) = rows.downcast_mut::<[[f64; 3]; 3]>() {
        *rows = polar_step(*rows);
    } else if let Some(rows) = rows.downcast_mut::<[[f32; 3]; 3]>() {
        let wide = polar_step(rows.map(|row| row.map(f64::from)));
        *rows = wide.map(|row| row.map(|entry| entry as f32));
    }
}

/// One Newton step towards the nearest rotation: `R - R (R^T R - I) / 2`.
fn polar_step(r: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let error: [[f64; 3]; 3] = core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            let dot = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j];
            dot - if i == j { 1.0 } else { 0.0 }
        })
    });
    core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            let correction: f64 = (0..3).map(|k| r[i][k] * error[k][j]).sum();
            r[i][j] - 0.5 * correction
        })
    })
}

pub(crate) fn checked_apply<T: Scalar + Add<Output = T> + Mul<Output = T>, const C: usize>(
    lhs: &Matrix<T, 3, 3>,
    rhs: &Matrix<T, 3, C>,
) -> Result<Matrix<T, 3, C>, crate::VioError> {
    let rhs = rhs.into_rows();
    let rows = lhs
        .into_rows()
        .map(|[x, y, z]| core::array::from_fn(|j| x * rhs[0][j] + y * rhs[1][j] + z * rhs[2][j]));
    if rows.iter().flatten().all(|entry| entry.is_finite()) {
        Ok(Matrix::from_rows(rows))
    } else {
        Err(crate::VioError::NonFiniteInput)
    }
}
