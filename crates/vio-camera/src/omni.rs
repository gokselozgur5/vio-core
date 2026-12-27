use core::ops::{Add, Div, Mul, Sub};

use vio_math::{checked_sqrt, Matrix, Scalar, Vec3, VioError};

use crate::{CameraModel, DoubleSphere, Pinhole};

/// Unified omnidirectional camera with mirror parameter `xi`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OmniCamera<T: Scalar> {
    intrinsics: Pinhole<T>,
    xi: T,
    model: DoubleSphere<T>,
}

impl<T> OmniCamera<T>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    /// Constructs a camera from finite `[fx, fy, cx, cy]` and a nonnegative `xi`.
    pub fn new(intrinsics: [T; 4], xi: T) -> Result<Self, VioError> {
        let model = DoubleSphere::unified(intrinsics, xi)?;
        let [fx, fy, cx, cy] = intrinsics;
        let intrinsics = Pinhole::new(fx, fy, cx, cy)?;
        if !xi.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        if xi < T::ZERO {
            return Err(VioError::InvalidParameter);
        }
        Ok(Self {
            intrinsics,
            xi,
            model,
        })
    }

    /// Projects a finite point inside the invertible field of view.
    pub fn project(&self, point: &Vec3<T>) -> Result<[T; 2], VioError> {
        self.model.project(point)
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
        self.model.project_with_jacobian(point)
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
