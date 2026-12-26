use core::ops::{Add, Div, Mul, Sub};

use vio_math::{checked_sqrt, Matrix, Scalar, Vec3, VioError};

use crate::{CameraModel, Pinhole};

/// Unified omnidirectional camera with mirror parameter `xi`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OmniCamera<T: Scalar> {
    intrinsics: Pinhole<T>,
    xi: T,
}

impl<T> OmniCamera<T>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    /// Constructs a camera from finite `[fx, fy, cx, cy]` and a nonnegative `xi`.
    pub fn new(intrinsics: [T; 4], xi: T) -> Result<Self, VioError> {
        let [fx, fy, cx, cy] = intrinsics;
        let intrinsics = Pinhole::new(fx, fy, cx, cy)?;
        if !xi.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        if xi < T::ZERO {
            return Err(VioError::InvalidParameter);
        }
        Ok(Self { intrinsics, xi })
    }

    fn geometry(&self, point: &Vec3<T>) -> Result<(T, T, T, T), VioError> {
        let [[x], [y], [z]] = point.into_rows();
        if ![x, y, z].into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        let squared = x * x + y * y + z * z;
        let d = checked_sqrt(squared)?;
        let denom = z + self.xi * d;
        // For `xi > 1` the image folds back at `z = -d / xi`.
        let folded = self.xi > T::ONE && self.xi * z + d <= T::ZERO;
        if squared * T::EPSILON == T::ZERO || denom <= T::ZERO || folded {
            return Err(VioError::InvalidProjection);
        }
        Ok((x, y, d, denom))
    }

    /// Projects a finite point inside the invertible field of view.
    pub fn project(&self, point: &Vec3<T>) -> Result<[T; 2], VioError> {
        let (x, y, _, denom) = self.geometry(point)?;
        let [fx, fy, cx, cy] = self.intrinsics.intrinsics();
        let pixel = [fx * (x / denom) + cx, fy * (y / denom) + cy];
        if !pixel.into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(pixel)
    }

    /// Recovers a unit camera-frame ray from a pixel in the invertible domain.
    pub fn unproject(&self, &[u, v]: &[T; 2]) -> Result<Vec3<T>, VioError> {
        let [fx, fy, cx, cy] = self.intrinsics.intrinsics();
        let [mx, my] = [(u - cx) / fx, (v - cy) / fy];
        if ![mx, my].into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        let r2 = mx * mx + my * my;
        let root = checked_sqrt(T::ONE + (T::ONE - self.xi * self.xi) * r2)?;
        let scale = (self.xi + root) / (T::ONE + r2);
        let ray = [scale * mx, scale * my, scale - self.xi];
        if !ray.into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(Vec3::from_rows(ray.map(|value| [value])))
    }

    /// Returns pixels and their camera-frame derivative.
    pub fn project_with_jacobian(
        &self,
        point: &Vec3<T>,
    ) -> Result<([T; 2], Matrix<T, 2, 3>), VioError> {
        let pixel = self.project(point)?;
        let (x, y, d, denom) = self.geometry(point)?;
        let z = point.into_rows()[2][0];
        let dk = [
            self.xi * (x / d),
            self.xi * (y / d),
            self.xi * (z / d) + T::ONE,
        ];
        let [fx, fy, _, _] = self.intrinsics.intrinsics();
        let denom2 = denom * denom;
        let rows = [
            [denom - x * dk[0], T::ZERO - x * dk[1], T::ZERO - x * dk[2]]
                .map(|value| fx * value / denom2),
            [T::ZERO - y * dk[0], denom - y * dk[1], T::ZERO - y * dk[2]]
                .map(|value| fy * value / denom2),
        ];
        if !rows.into_iter().flatten().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok((pixel, Matrix::from_rows(rows)))
    }
}

impl<T> CameraModel<T> for OmniCamera<T>
where
    T: Scalar + Send + Sync + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    fn project(&self, point: &Vec3<T>) -> Result<[T; 2], VioError> {
        OmniCamera::project(self, point)
    }

    fn project_with_jacobian(
        &self,
        point: &Vec3<T>,
    ) -> Result<([T; 2], Matrix<T, 2, 3>), VioError> {
        OmniCamera::project_with_jacobian(self, point)
    }

    fn unproject(&self, pixel: &[T; 2]) -> Result<Vec3<T>, VioError> {
        OmniCamera::unproject(self, pixel)
    }
}
