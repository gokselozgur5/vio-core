//! Midpoint triangulation of two calibrated bearing rays.

use vio_math::{So3, Vec3, VioError};

/// Bearings of one point, each in its own camera frame. Lengths are ignored.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayPair<T> {
    pub first: Vec3<T>,
    pub second: Vec3<T>,
}

/// A point in the first camera frame and its distance along each unit ray.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triangulation<T> {
    pub point: Vec3<T>,
    pub first_depth: T,
    pub second_depth: T,
}

macro_rules! impl_triangulate {
    ($scalar:ty) => {
        impl RayPair<$scalar> {
            /// Returns the midpoint of the closest points on the two rays.
            /// `rotation` maps second-camera vectors into the first frame and
            /// `centre` is the second camera centre in the first frame.
            /// A squared ray sine of at most machine epsilon returns `SingularMatrix`.
            /// A depth that is not positive or a gap above `max_gap` returns
            /// `InvalidProjection`. Nonfinite inputs or results return `NonFiniteInput`,
            /// and zero rays or a negative `max_gap` return `InvalidParameter`.
            pub fn triangulate(
                &self,
                rotation: &So3<$scalar>,
                centre: &Vec3<$scalar>,
                max_gap: $scalar,
            ) -> Result<Triangulation<$scalar>, VioError> {
                if !max_gap.is_finite() {
                    return Err(VioError::NonFiniteInput);
                }
                if max_gap < 0.0 {
                    return Err(VioError::InvalidParameter);
                }
                let first = Self::unit(&self.first)?;
                let second = Self::unit(&rotation.act(&self.second)?)?;
                let normal = first.cross(&second)?;
                let [[x], [y], [z]] = normal.into_rows();
                let sine_squared = x * x + y * y + z * z;
                if sine_squared <= <$scalar>::EPSILON {
                    return Err(VioError::SingularMatrix);
                }
                let along = |ray: &Vec3<$scalar>| -> Result<$scalar, VioError> {
                    let [[a], [b], [c]] = centre.cross(ray)?.into_rows();
                    Ok((a * x + b * y + c * z) / sine_squared)
                };
                let (first_depth, second_depth) = (along(&second)?, along(&first)?);
                let (p, q, c) = (first.into_rows(), second.into_rows(), centre.into_rows());
                let near: [[$scalar; 1]; 3] = core::array::from_fn(|i| [first_depth * p[i][0]]);
                let far: [[$scalar; 1]; 3] =
                    core::array::from_fn(|i| [c[i][0] + second_depth * q[i][0]]);
                let apart = core::array::from_fn(|i| [near[i][0] - far[i][0]]);
                let gap = Vec3::from_rows(apart).checked_norm()?;
                if first_depth <= 0.0 || second_depth <= 0.0 || gap > max_gap {
                    return Err(VioError::InvalidProjection);
                }
                let point = core::array::from_fn(|i| [0.5 * (near[i][0] + far[i][0])]);
                if !point.iter().flatten().all(|v: &$scalar| v.is_finite()) {
                    return Err(VioError::NonFiniteInput);
                }
                Ok(Triangulation {
                    point: Vec3::from_rows(point),
                    first_depth,
                    second_depth,
                })
            }

            fn unit(ray: &Vec3<$scalar>) -> Result<Vec3<$scalar>, VioError> {
                let length = ray.checked_norm()?;
                if length == 0.0 {
                    return Err(VioError::InvalidParameter);
                }
                Ok(Vec3::from_rows(ray.into_rows().map(|[v]| [v / length])))
            }
        }
    };
}

impl_triangulate!(f32);
impl_triangulate!(f64);
