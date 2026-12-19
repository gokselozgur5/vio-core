use crate::{Matrix, Scalar, So3, Vec3, VioError};
use core::ops::{Add, Mul, Neg};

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
