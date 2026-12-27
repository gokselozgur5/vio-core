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
    ///
    /// This differs from [`CameraModel::unproject`], which returns the same
    /// direction with length one.
    pub fn unproject(&self, &[u, v]: &[T; 2]) -> Result<Vec3<T>, VioError> {
        let x = (u - self.cx) / self.fx;
        let y = (v - self.cy) / self.fy;
        if !x.is_finite() || !y.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        Ok(Vec3::from_rows([[x], [y], [T::ONE]]))
    }
}

impl Pinhole<f64> {
    /// Derives intrinsics for an integer crop followed by a center-aligned resize.
    ///
    /// Coordinates are ordered as x, y and sizes as width, height. Integer
    /// coordinates are pixel centers. Measured from the crop origin, the resize
    /// maps a coordinate `p` to `(p + 0.5) * scale - 0.5` on each axis.
    /// Empty sizes and crops outside the source return `InvalidParameter`.
    pub fn crop_resize(
        &self,
        source_size: [u32; 2],
        crop_origin: [u32; 2],
        crop_size: [u32; 2],
        output_size: [u32; 2],
    ) -> Result<Self, VioError> {
        for axis in 0..2 {
            let end = crop_origin[axis].checked_add(crop_size[axis]);
            if crop_size[axis] == 0
                || output_size[axis] == 0
                || end.is_none_or(|end| end > source_size[axis])
            {
                return Err(VioError::InvalidParameter);
            }
        }
        let [sx, sy] =
            core::array::from_fn(|axis| f64::from(output_size[axis]) / f64::from(crop_size[axis]));
        Self::new(
            self.fx * sx,
            self.fy * sy,
            (self.cx - f64::from(crop_origin[0])) * sx + (sx - 1.0) / 2.0,
            (self.cy - f64::from(crop_origin[1])) * sy + (sy - 1.0) / 2.0,
        )
    }
}

impl Pinhole<f32> {
    /// Derives intrinsics using the pixel-center mapping of [`Pinhole::<f64>::crop_resize`].
    ///
    /// Computes from exact raster dimensions in double precision and rounds the
    /// resulting intrinsics to single precision before validating them.
    pub fn crop_resize(
        &self,
        source_size: [u32; 2],
        crop_origin: [u32; 2],
        crop_size: [u32; 2],
        output_size: [u32; 2],
    ) -> Result<Self, VioError> {
        let camera = Pinhole::<f64> {
            fx: self.fx.into(),
            fy: self.fy.into(),
            cx: self.cx.into(),
            cy: self.cy.into(),
        };
        let derived = camera.crop_resize(source_size, crop_origin, crop_size, output_size)?;
        Self::new(
            derived.fx as f32,
            derived.fy as f32,
            derived.cx as f32,
            derived.cy as f32,
        )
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
        let [[x], [y], [_]] = Pinhole::unproject(self, pixel)?.into_rows();
        // Scaling by the largest component keeps the squares finite.
        let scale = if x.abs() > y.abs() { x.abs() } else { y.abs() };
        let scale = if scale > T::ONE { scale } else { T::ONE };
        let [x, y, z] = [x / scale, y / scale, T::ONE / scale];
        let norm = (x * x + y * y + z * z).sqrt();
        Ok(Vec3::from_rows([[x / norm], [y / norm], [z / norm]]))
    }
}
