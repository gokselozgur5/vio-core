use crate::{Matrix, Scalar, So3, Vec3, VioError};
use core::ops::{Add, Div, Mul, Neg};

trait ScaleOps: Scalar {
    fn exp_finite(self) -> Result<Self, VioError>;
    fn ln_positive(self) -> Result<Self, VioError>;
}

macro_rules! impl_scale_ops {
    ($scalar:ty) => {
        impl ScaleOps for $scalar {
            fn exp_finite(self) -> Result<Self, VioError> {
                if !self.is_finite() {
                    return Err(VioError::NonFiniteInput);
                }
                let value = crate::elementary::exp(f64::from(self)) as Self;
                value
                    .is_finite()
                    .then_some(value)
                    .ok_or(VioError::NonFiniteInput)
            }

            fn ln_positive(self) -> Result<Self, VioError> {
                let scale = checked_scale(self)?;
                let value = crate::elementary::ln(f64::from(scale)) as Self;
                value
                    .is_finite()
                    .then_some(value)
                    .ok_or(VioError::NonFiniteInput)
            }
        }
    };
}

impl_scale_ops!(f32);
impl_scale_ops!(f64);

fn finite<T: Scalar>(value: T) -> Result<T, VioError> {
    value
        .is_finite()
        .then_some(value)
        .ok_or(VioError::NonFiniteInput)
}

/// A similarity acting on column vectors as `scale * rot * point + trans`.
///
/// Apply a right perturbation as `sim.compose(&Sim3::exp(&delta)?)`, where
/// `delta = [rho_x, rho_y, rho_z, theta_x, theta_y, theta_z, sigma]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sim3<T: Scalar> {
    pub scale: T,
    pub rot: So3<T>,
    pub trans: Vec3<T>,
}

impl<T: Scalar + From<u8>> Sim3<T> {
    /// Returns the identity similarity.
    pub fn identity() -> Self {
        Self {
            scale: T::ONE,
            rot: So3::identity(),
            trans: Vec3::zeros(),
        }
    }
}

pub(crate) fn checked_scale<T: Scalar>(scale: T) -> Result<T, VioError> {
    if !scale.is_finite() {
        return Err(VioError::NonFiniteInput);
    }
    if scale <= T::ZERO {
        return Err(VioError::InvalidParameter);
    }
    Ok(scale)
}

impl<T: Scalar + Add<Output = T> + Mul<Output = T>> Sim3<T> {
    /// Transforms a point as `scale * rot * point + trans`.
    /// Returns `InvalidParameter` for a nonpositive scale and `NonFiniteInput` for overflow.
    pub fn act(&self, point: &Vec3<T>) -> Result<Vec3<T>, VioError> {
        let scale = checked_scale(self.scale)?;
        let rotated = self.rot.act(point)?.into_rows();
        let translation = self.trans.into_rows();
        let mapped = core::array::from_fn(|i| [scale * rotated[i][0] + translation[i][0]]);
        if mapped.iter().flatten().all(|value| value.is_finite()) {
            Ok(Matrix::from_rows(mapped))
        } else {
            Err(VioError::NonFiniteInput)
        }
    }

    /// Composes similarities, applying the right-hand transform first.
    pub fn compose(&self, rhs: &Self) -> Result<Self, VioError> {
        let scale = checked_scale(self.scale)? * checked_scale(rhs.scale)?;
        if !scale.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        Ok(Self {
            scale,
            rot: self.rot.compose(&rhs.rot)?,
            trans: self.act(&rhs.trans)?,
        })
    }
}

impl<T: Scalar + Add<Output = T> + Mul<Output = T> + Div<Output = T> + Neg<Output = T>> Sim3<T> {
    /// Returns the similarity that reverses this transform.
    /// Returns `InvalidParameter` for a nonpositive scale and `NonFiniteInput` for overflow.
    pub fn inverse(&self) -> Result<Self, VioError> {
        let scale = T::ONE / checked_scale(self.scale)?;
        if !scale.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        let rot = self.rot.inverse();
        let mapped = rot.act(&self.trans)?.into_rows();
        let trans = mapped.map(|[value]| [-scale * value]);
        if trans.iter().flatten().all(|value| value.is_finite()) {
            Ok(Self {
                scale,
                rot,
                trans: Matrix::from_rows(trans),
            })
        } else {
            Err(VioError::NonFiniteInput)
        }
    }
}
