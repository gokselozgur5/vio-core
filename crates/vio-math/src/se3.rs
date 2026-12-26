use crate::so3::checked_apply;
use crate::{Matrix, Scalar, So3, Vec3, VioError};
use core::ops::{Add, Div, Mul, Neg, Sub};

/// A rigid pose acting on column vectors as `rot * point + trans`.
///
/// Apply a right perturbation as `pose.compose(&Se3::exp(&delta)?)`, where
/// `delta = [rho_x, rho_y, rho_z, theta_x, theta_y, theta_z]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Se3<T: Scalar> {
    pub rot: So3<T>,
    pub trans: Vec3<T>,
}

impl<T: Scalar + From<u8>> Se3<T> {
    /// Returns the identity pose.
    pub fn identity() -> Self {
        Self {
            rot: So3::identity(),
            trans: Vec3::zeros(),
        }
    }
}

impl<T: Scalar + Add<Output = T> + Mul<Output = T>> Se3<T> {
    /// Transforms a point, returning `NonFiniteInput` for non-finite values or overflow.
    pub fn act(&self, point: &Vec3<T>) -> Result<Vec3<T>, VioError> {
        let rotated = self.rot.act(point)?.into_rows();
        let translation = self.trans.into_rows();
        let sum = core::array::from_fn(|i| [rotated[i][0] + translation[i][0]]);
        if sum.iter().flatten().all(|value| value.is_finite()) {
            Ok(Matrix::from_rows(sum))
        } else {
            Err(VioError::NonFiniteInput)
        }
    }

    /// Composes poses, applying the right-hand pose first.
    /// Returns the same numerical errors as [`Self::act`].
    pub fn compose(&self, rhs: &Self) -> Result<Self, VioError> {
        Ok(Self {
            rot: self.rot.compose(&rhs.rot)?,
            trans: self.act(&rhs.trans)?,
        })
    }
}

impl<T: Scalar + Add<Output = T> + Mul<Output = T> + Neg<Output = T>> Se3<T> {
    /// Returns the pose that reverses this transform.
    /// Returns `NonFiniteInput` for non-finite translation or overflow.
    pub fn inverse(&self) -> Result<Self, VioError> {
        let rot = self.rot.inverse();
        let trans = rot.act(&self.trans)?.into_rows().map(|[value]| [-value]);
        Ok(Self {
            rot,
            trans: Matrix::from_rows(trans),
        })
    }
}

impl<T> Se3<T>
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
    /// Exponentiates a tangent ordered as translation coordinates then rotation in radians.
    /// Returns `NonFiniteInput` for non-finite coordinates or overflow.
    pub fn exp(tangent: &Matrix<T, 6, 1>) -> Result<Self, VioError> {
        let [x, y, z, wx, wy, wz] = tangent.into_rows();
        let rho = Vec3::from_rows([x, y, z]);
        let theta = Vec3::from_rows([wx, wy, wz]);
        Ok(Self {
            rot: So3::exp(&theta)?,
            trans: checked_apply(&So3::left_jacobian(&theta)?, &rho)?,
        })
    }

    /// Returns the tangent with the principal rotation vector from [`So3::log`].
    /// Returns `NonFiniteInput` for non-finite translation or overflow.
    pub fn log(&self) -> Result<Matrix<T, 6, 1>, VioError> {
        let theta = self.rot.log();
        let inverse = So3::left_jacobian_inverse(&theta)?;
        let [x, y, z] = checked_apply(&inverse, &self.trans)?.into_rows();
        let [a, b, c] = theta.into_rows();
        Ok(Matrix::from_rows([x, y, z, a, b, c]))
    }

    /// Interpolates toward `end` along a constant body twist, as a right update:
    /// `self * Exp(fraction * Log(self^-1 * end))`.
    ///
    /// Fractions 0 and 1 give the endpoints up to rounding; others outside that
    /// range extrapolate. The relative rotation follows [`So3::log`]'s principal
    /// branch. Returns `NonFiniteInput` for non-finite values or overflow.
    pub fn interpolate(&self, end: &Self, fraction: T) -> Result<Self, VioError> {
        let twist = self.inverse()?.compose(end)?.log()?;
        let step = twist.into_rows().map(|[value]| [fraction * value]);
        self.compose(&Self::exp(&Matrix::from_rows(step))?)
    }
}
