use core::ops::{Add, Div, Mul, Sub};

use vio_math::{Matrix, Scalar, Vec3, VioError};

use crate::{CameraModel, DoubleSphere};

/// Unified omnidirectional camera with mirror parameter `xi`.
///
/// This is the `DoubleSphere` model with `alpha` equal to zero and the field of
/// view of the unified model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OmniCamera<T: Scalar> {
    model: DoubleSphere<T>,
}

impl<T> OmniCamera<T>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    /// Constructs a camera from finite `[fx, fy, cx, cy]` and a nonnegative `xi`.
    pub fn new(intrinsics: [T; 4], xi: T) -> Result<Self, VioError> {
        DoubleSphere::unified(intrinsics, xi).map(|model| Self { model })
    }

    /// Projects a finite point inside the invertible field of view.
    pub fn project(&self, point: &Vec3<T>) -> Result<[T; 2], VioError> {
        self.model.project(point)
    }

    /// Recovers a unit camera-frame ray from a pixel in the invertible domain.
    pub fn unproject(&self, pixel: &[T; 2]) -> Result<Vec3<T>, VioError> {
        self.model.unproject(pixel)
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
