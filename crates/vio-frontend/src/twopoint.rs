//! Epipolar geometry for calibrated bearings and a known relative rotation.

use vio_math::{Scalar, So3, Vec3, VioError};

/// Corresponding bearings in the source and destination camera frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BearingMatch<T> {
    pub source: Vec3<T>,
    pub destination: Vec3<T>,
}

macro_rules! impl_bearing_match {
    ($scalar:ty) => {
        impl BearingMatch<$scalar> {
            /// Returns the cross product of the unit source ray rotated into the
            /// destination frame and the unit destination ray.
            /// Zero rays return `InvalidParameter`; nonfinite rays return `NonFiniteInput`.
            pub fn epipolar_normal(
                &self,
                rotation: &So3<$scalar>,
            ) -> Result<Vec3<$scalar>, VioError> {
                rotation
                    .act(&Self::unit(&self.source)?)?
                    .cross(&Self::unit(&self.destination)?)
            }

            /// Estimates a unit translation direction, up to sign, from two matches.
            ///
            /// The relative pose maps source points to destination points as
            /// `rotation * point + translation`. The result is in the destination frame.
            /// Returns `SingularMatrix` if the squared sine between either ray pair
            /// or between the two epipolar plane normals is at most machine epsilon.
            /// Invalid rays return the errors documented by [Self::epipolar_normal].
            pub fn translation_direction(
                &self,
                other: &Self,
                rotation: &So3<$scalar>,
            ) -> Result<Vec3<$scalar>, VioError> {
                let first = self.epipolar_normal(rotation)?;
                let second = other.epipolar_normal(rotation)?;
                let first = Self::unit_constraint(first)?;
                let second = Self::unit_constraint(second)?;
                Self::unit_constraint(first.cross(&second)?)
            }

            /// Scores a match with the signed residual `((R * source) × destination) · t`
            /// after normalizing both bearings and `t` to unit length.
            /// Rotation and translation follow [Self::translation_direction].
            /// Zero vectors return `InvalidParameter`. Nonfinite inputs return `NonFiniteInput`.
            pub fn epipolar_residual(
                &self,
                rotation: &So3<$scalar>,
                translation: &Vec3<$scalar>,
            ) -> Result<$scalar, VioError> {
                let direction = Self::unit(translation)?;
                let normal = self.epipolar_normal(rotation)?;
                Ok(normal.transpose().checked_mul(&direction)?.into_rows()[0][0])
            }

            fn unit_constraint(vector: Vec3<$scalar>) -> Result<Vec3<$scalar>, VioError> {
                let [[x], [y], [z]] = vector.into_rows();
                if x * x + y * y + z * z <= <$scalar>::EPSILON {
                    return Err(VioError::SingularMatrix);
                }
                Self::unit(&vector)
            }

            fn unit(vector: &Vec3<$scalar>) -> Result<Vec3<$scalar>, VioError> {
                let values = vector.into_rows().map(|[value]| value);
                if !values.into_iter().all(<$scalar>::is_finite) {
                    return Err(VioError::NonFiniteInput);
                }
                let [x, y, z] = values.map(<$scalar>::abs);
                let scale = x.max(y).max(z);
                if scale == 0.0 {
                    return Err(VioError::InvalidParameter);
                }
                let scaled = values.map(|value| value / scale);
                let [x, y, z] = scaled;
                let length = Scalar::sqrt(x * x + y * y + z * z);
                Ok(Vec3::from_rows(scaled.map(|value| [value / length])))
            }
        }
    };
}

impl_bearing_match!(f32);
impl_bearing_match!(f64);
