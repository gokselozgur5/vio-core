use core::ops::{Add, Mul, Neg};
use vio_math::{Scalar, Se3, VioError};

/// One camera of a multi-camera calibration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraExtrinsic<T: Scalar> {
    /// Identifier that is unique within the calibration.
    pub id: u32,
    /// Maps points in this camera's frame into the body frame.
    pub body_from_camera: Se3<T>,
}

/// Returns the pose mapping points in the `source` camera frame into the
/// `target` camera frame: `target.body_from_camera^-1 * source.body_from_camera`.
///
/// # Errors
///
/// [`VioError::InvalidParameter`] when both records carry the same ID, and
/// `NonFiniteInput` for a non-finite translation or overflow.
pub fn relative_extrinsic<T>(
    target: &CameraExtrinsic<T>,
    source: &CameraExtrinsic<T>,
) -> Result<Se3<T>, VioError>
where
    T: Scalar + Add<Output = T> + Mul<Output = T> + Neg<Output = T>,
{
    if target.id == source.id {
        return Err(VioError::InvalidParameter);
    }
    let camera_from_body = target.body_from_camera.inverse()?;
    camera_from_body.compose(&source.body_from_camera)
}
