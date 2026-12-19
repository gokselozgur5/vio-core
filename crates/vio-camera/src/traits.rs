use vio_math::{Matrix, Scalar, Vec3, VioError};

/// A camera model mapping camera-frame points to pixels and pixels to rays.
pub trait CameraModel<T: Scalar>: Copy + Send + Sync {
    /// Projects a camera-frame point to pixel coordinates.
    fn project(&self, p_cam: &Vec3<T>) -> Result<[T; 2], VioError>;

    /// Projects a point and returns the derivative with respect to camera-frame coordinates.
    fn project_with_jacobian(&self, p_cam: &Vec3<T>)
        -> Result<([T; 2], Matrix<T, 2, 3>), VioError>;

    /// Recovers a camera-frame viewing ray from pixel coordinates.
    fn unproject(&self, pixel: &[T; 2]) -> Result<Vec3<T>, VioError>;
}
