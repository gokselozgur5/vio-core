use vio_math::{Matrix, Scalar, Vec3, VioError};

/// A camera model mapping camera-frame points to pixels and pixels to rays.
pub trait CameraModel<T: Scalar>: Copy + Send + Sync {
    /// Projects a camera-frame point to pixel coordinates.
    fn project(&self, p_cam: &Vec3<T>) -> Result<[T; 2], VioError>;

    /// Projects a point and returns the derivative with respect to camera-frame coordinates.
    fn project_with_jacobian(&self, p_cam: &Vec3<T>)
        -> Result<([T; 2], Matrix<T, 2, 3>), VioError>;

    /// Recovers a camera-frame viewing ray from pixel coordinates.
    ///
    /// The ray has length one for every model.
    fn unproject(&self, pixel: &[T; 2]) -> Result<Vec3<T>, VioError>;

    /// Recovers one viewing ray of length one per pixel, keeping input order.
    ///
    /// Slot `i` of `rays` receives the result of [`Self::unproject`] for `pixels[i]`,
    /// so an invalid pixel does not stop the batch. Slots past the last pixel are
    /// left unchanged.
    ///
    /// Returns [`VioError::InvalidParameter`] before writing any slot when `rays`
    /// is shorter than `pixels`.
    fn unproject_batch(
        &self,
        pixels: &[[T; 2]],
        rays: &mut [Result<Vec3<T>, VioError>],
    ) -> Result<(), VioError> {
        if rays.len() < pixels.len() {
            return Err(VioError::InvalidParameter);
        }
        for (ray, pixel) in rays.iter_mut().zip(pixels) {
            *ray = self.unproject(pixel);
        }
        Ok(())
    }
}
