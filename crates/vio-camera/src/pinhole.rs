use core::ops::{Add, Div, Mul, Neg, Sub};

use vio_math::{Matrix, Scalar, Vec3, VioError};

use crate::CameraModel;

/// Calibrated pinhole camera with focal lengths and principal point in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pinhole<T: Scalar> {
    fx: T,
    fy: T,
    cx: T,
    cy: T,
}

impl<T: Scalar> Pinhole<T> {
    /// Constructs a camera from finite intrinsics and strictly positive focal lengths.
    ///
    /// Returns [`VioError::NonFiniteInput`] for non-finite intrinsics and
    /// [`VioError::InvalidParameter`] for nonpositive focal lengths.
    pub fn new(fx: T, fy: T, cx: T, cy: T) -> Result<Self, VioError> {
        if ![fx, fy, cx, cy].into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        if fx <= T::ZERO || fy <= T::ZERO {
            return Err(VioError::InvalidParameter);
        }
        Ok(Self { fx, fy, cx, cy })
    }

    /// Returns the intrinsics in the order `[fx, fy, cx, cy]`.
    pub fn intrinsics(&self) -> [T; 4] {
        [self.fx, self.fy, self.cx, self.cy]
    }
}

impl<T> Pinhole<T>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    /// Projects a finite point with strictly positive camera-frame depth.
    pub fn project(&self, p_cam: &Vec3<T>) -> Result<[T; 2], VioError> {
        let [[x], [y], [z]] = p_cam.into_rows();
        if ![x, y, z].into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        if z <= T::ZERO {
            return Err(VioError::InvalidProjection);
        }
        let pixel = [self.fx * (x / z) + self.cx, self.fy * (y / z) + self.cy];
        if !pixel.into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(pixel)
    }

    /// Returns a camera-frame ray with depth one.
    pub fn unproject(&self, &[u, v]: &[T; 2]) -> Result<Vec3<T>, VioError> {
        let x = (u - self.cx) / self.fx;
        let y = (v - self.cy) / self.fy;
        if !x.is_finite() || !y.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        Ok(Vec3::from_rows([[x], [y], [T::ONE]]))
    }
}

impl<T> CameraModel<T> for Pinhole<T>
where
    T: Scalar
        + Send
        + Sync
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Neg<Output = T>,
{
    fn project(&self, p_cam: &Vec3<T>) -> Result<[T; 2], VioError> {
        Pinhole::project(self, p_cam)
    }

    fn project_with_jacobian(
        &self,
        p_cam: &Vec3<T>,
    ) -> Result<([T; 2], Matrix<T, 2, 3>), VioError> {
        let pixel = self.project(p_cam)?;
        let [[x], [y], [z]] = p_cam.into_rows();
        let du_dx = self.fx / z;
        let dv_dy = self.fy / z;
        let rows = [
            [du_dx, T::ZERO, -du_dx * (x / z)],
            [T::ZERO, dv_dy, -dv_dy * (y / z)],
        ];
        if !rows.into_iter().flatten().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok((pixel, Matrix::from_rows(rows)))
    }

    fn unproject(&self, pixel: &[T; 2]) -> Result<Vec3<T>, VioError> {
        Pinhole::unproject(self, pixel)
    }
}
