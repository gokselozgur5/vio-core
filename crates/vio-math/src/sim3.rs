use crate::so3::checked_apply;
use crate::{Matrix, Scalar, So3, Vec3, VioError};
use core::ops::{Add, Div, Mul, Neg, Sub};

trait ScaleOps: Scalar {
    fn exp_finite(self) -> Result<Self, VioError>;
    fn expm1_finite(self) -> Result<Self, VioError>;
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

            fn expm1_finite(self) -> Result<Self, VioError> {
                if !self.is_finite() {
                    return Err(VioError::NonFiniteInput);
                }
                let value = crate::elementary::expm1(f64::from(self)) as Self;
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

fn scale_gain<T>(sigma: T) -> Result<T, VioError>
where
    T: ScaleOps
        + From<u8>
        + From<f32>
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>,
{
    moment(sigma, 0)
}

fn moment<T>(sigma: T, order: u8) -> Result<T, VioError>
where
    T: ScaleOps
        + From<u8>
        + From<f32>
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>,
{
    if sigma.abs() < T::ONE / T::from(1_000.0_f32) {
        let mut power = T::ONE;
        let mut value = T::ONE / T::from(order + 1);
        let mut k = 1_u8;
        while k < 12 {
            power = power * sigma / T::from(k);
            value = value + power / T::from(order + k + 1);
            k += 1;
        }
        return finite(value);
    }
    let mut value = finite(sigma.expm1_finite()? / sigma)?;
    let raised = sigma.exp_finite()?;
    let mut n = 1_u8;
    while n <= order {
        value = finite((raised - T::from(n) * value) / sigma)?;
        n += 1;
    }
    Ok(value)
}

fn translation_map<T>(theta: &Vec3<T>, sigma: T) -> Result<Matrix<T, 3, 3>, VioError>
where
    T: ScaleOps
        + From<u8>
        + From<f32>
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Neg<Output = T>,
{
    if !sigma.is_finite() {
        return Err(VioError::NonFiniteInput);
    }
    if sigma == T::ZERO {
        return So3::left_jacobian(theta);
    }
    let scale = sigma.exp_finite()?;
    let gain = scale_gain(sigma)?;
    let (angle, _) = So3::angle_axis(theta)?;
    if angle == T::ZERO {
        let rows =
            core::array::from_fn(|i| core::array::from_fn(|j| if i == j { gain } else { T::ZERO }));
        return Ok(Matrix::from_rows(rows));
    }
    if angle <= T::ONE / T::from(1_000.0_f32) {
        return small_angle_map(theta, sigma);
    }
    let (sin, cos) = angle.sin_cos();
    let denom = finite(sigma * sigma + angle * angle)?;
    let skew_gain = finite((scale * (sigma * sin - angle * cos) + angle) / (denom * angle))?;
    let int_cos = finite((scale * (sigma * cos + angle * sin) - sigma) / denom)?;
    let square_gain = finite((gain - int_cos) / (angle * angle))?;
    let [x, y, z] = theta.into_rows().map(|[c]| c);
    let skew = [[T::ZERO, -z, y], [z, T::ZERO, -x], [-y, x, T::ZERO]];
    let axis = [x, y, z];
    let squared = x * x + y * y + z * z;
    let rows = core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            let id = if i == j { T::ONE } else { T::ZERO };
            gain * id + skew_gain * skew[i][j] + square_gain * (axis[i] * axis[j] - id * squared)
        })
    });
    if rows.iter().flatten().all(|v| v.is_finite()) {
        Ok(Matrix::from_rows(rows))
    } else {
        Err(VioError::NonFiniteInput)
    }
}

fn small_angle_map<T>(theta: &Vec3<T>, sigma: T) -> Result<Matrix<T, 3, 3>, VioError>
where
    T: ScaleOps
        + From<u8>
        + From<f32>
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Neg<Output = T>,
{
    let scalar = <T as From<f32>>::from;
    let gain = moment(sigma, 0)?;
    let i1 = moment(sigma, 1)?;
    let i2 = moment(sigma, 2)?;
    let i3 = moment(sigma, 3)?;
    let i4 = moment(sigma, 4)?;
    let i5 = moment(sigma, 5)?;
    let i6 = moment(sigma, 6)?;
    let [x, y, z] = theta.into_rows().map(|[c]| c);
    let squared = x * x + y * y + z * z;
    let skew_gain = finite(i1 + squared * (squared * i5 / scalar(120.0) - i3 / scalar(6.0)))?;
    let square_gain =
        finite(i2 / scalar(2.0) + squared * (squared * i6 / scalar(720.0) - i4 / scalar(24.0)))?;
    let skew = [[T::ZERO, -z, y], [z, T::ZERO, -x], [-y, x, T::ZERO]];
    let axis = [x, y, z];
    let rows = core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            let id = if i == j { T::ONE } else { T::ZERO };
            gain * id + skew_gain * skew[i][j] + square_gain * (axis[i] * axis[j] - id * squared)
        })
    });
    if rows.iter().flatten().all(|v| v.is_finite()) {
        Ok(Matrix::from_rows(rows))
    } else {
        Err(VioError::NonFiniteInput)
    }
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

impl<T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T>> Sim3<T> {
    /// Differentiates the point action at zero right perturbation.
    ///
    /// Columns are local translation, local rotation, and log scale, in the
    /// same order as the Sim(3) exponential tangent. The blocks are
    /// `sR`, `-sR [point]_x`, and `sR point`.
    ///
    /// Returns `InvalidParameter` for nonpositive scale and `NonFiniteInput`
    /// for non-finite scale, point coordinates, or Jacobian entries.
    pub fn act_jacobian(&self, point: &Vec3<T>) -> Result<Matrix<T, 3, 7>, VioError> {
        let scale = checked_scale(self.scale)?;
        let [[x], [y], [z]] = point.into_rows();
        let rows = self.rot.matrix().into_rows().map(|row| {
            let [a, b, c] = row.map(|value| scale * value);
            [
                a,
                b,
                c,
                c * y - b * z,
                a * z - c * x,
                b * x - a * y,
                a * x + b * y + c * z,
            ]
        });
        if rows.iter().flatten().all(|value| value.is_finite()) {
            Ok(Matrix::from_rows(rows))
        } else {
            Err(VioError::NonFiniteInput)
        }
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

impl Sim3<f32> {
    /// Exponentiates a tangent ordered as translation, rotation, then log scale.
    /// Returns `NonFiniteInput` for non-finite coordinates or overflow.
    pub fn exp(tangent: &Matrix<f32, 7, 1>) -> Result<Self, VioError> {
        exp_tangent(tangent)
    }

    /// Returns the tangent with the principal rotation vector from [`So3::log`].
    /// Returns `InvalidParameter` for a nonpositive scale and `NonFiniteInput` for overflow.
    pub fn log(&self) -> Result<Matrix<f32, 7, 1>, VioError> {
        log_tangent(self)
    }
}

impl Sim3<f64> {
    /// Exponentiates a tangent ordered as translation, rotation, then log scale.
    /// Returns `NonFiniteInput` for non-finite coordinates or overflow.
    pub fn exp(tangent: &Matrix<f64, 7, 1>) -> Result<Self, VioError> {
        exp_tangent(tangent)
    }

    /// Returns the tangent with the principal rotation vector from [`So3::log`].
    /// Returns `InvalidParameter` for a nonpositive scale and `NonFiniteInput` for overflow.
    pub fn log(&self) -> Result<Matrix<f64, 7, 1>, VioError> {
        log_tangent(self)
    }
}

fn exp_tangent<T>(tangent: &Matrix<T, 7, 1>) -> Result<Sim3<T>, VioError>
where
    T: ScaleOps
        + From<f32>
        + From<u8>
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Neg<Output = T>,
{
    let [x, y, z, wx, wy, wz, sigma] = tangent.into_rows();
    let rho = Vec3::from_rows([x, y, z]);
    let theta = Vec3::from_rows([wx, wy, wz]);
    Ok(Sim3 {
        scale: sigma[0].exp_finite()?,
        rot: So3::exp(&theta)?,
        trans: checked_apply(&translation_map(&theta, sigma[0])?, &rho)?,
    })
}

fn log_tangent<T>(sim: &Sim3<T>) -> Result<Matrix<T, 7, 1>, VioError>
where
    T: ScaleOps
        + From<f32>
        + From<u8>
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Neg<Output = T>,
{
    let sigma = sim.scale.ln_positive()?;
    let theta = sim.rot.log();
    let rho = checked_apply(&invert_map(&translation_map(&theta, sigma)?)?, &sim.trans)?;
    let [x, y, z] = rho.into_rows();
    let [a, b, c] = theta.into_rows();
    Ok(Matrix::from_rows([x, y, z, a, b, c, [sigma]]))
}

fn invert_map<T>(map: &Matrix<T, 3, 3>) -> Result<Matrix<T, 3, 3>, VioError>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let [[a, b, c], [d, e, f], [g, h, i]] = map.into_rows();
    let det = finite(a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g))?;
    if det == T::ZERO {
        return Err(VioError::SingularMatrix);
    }
    let inv = finite(T::ONE / det)?;
    let rows = [
        [
            (e * i - f * h) * inv,
            (c * h - b * i) * inv,
            (b * f - c * e) * inv,
        ],
        [
            (f * g - d * i) * inv,
            (a * i - c * g) * inv,
            (c * d - a * f) * inv,
        ],
        [
            (d * h - e * g) * inv,
            (b * g - a * h) * inv,
            (a * e - b * d) * inv,
        ],
    ];
    if rows.iter().flatten().all(|value| value.is_finite()) {
        Ok(Matrix::from_rows(rows))
    } else {
        Err(VioError::NonFiniteInput)
    }
}

#[cfg(test)]
mod tests {
    use super::{moment, ScaleOps};

    // REQ-014: the series applies below 1e-3, so 1e-3 itself takes the recurrence.
    #[test]
    fn log_scale_of_exactly_1e_3_uses_the_closed_form_in_f64() {
        let sigma = 1.0e-3_f64;
        let raised = sigma.exp_finite().unwrap();
        let mut expected = sigma.expm1_finite().unwrap() / sigma;
        for n in [1.0, 2.0] {
            expected = (raised - n * expected) / sigma;
        }
        assert_eq!(moment(sigma, 2).unwrap().to_bits(), expected.to_bits());
    }
}
