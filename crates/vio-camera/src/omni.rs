use core::ops::{Add, Div, Mul, Sub};

use vio_math::{checked_sqrt, Scalar, Vec3, VioError};

use crate::Pinhole;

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
        let d = checked_sqrt(x * x + y * y + z * z)?;
        let denom = z + self.xi * d;
        // For `xi > 1` the image folds back at `z = -d / xi`.
        let folded = self.xi > T::ONE && self.xi * z + d <= T::ZERO;
        if denom <= T::ZERO || folded {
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
}
