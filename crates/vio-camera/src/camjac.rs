use vio_math::{Matrix, Scalar, Vec3};

/// Projection value and derivatives with respect to the camera-frame point
/// and the eight calibration parameters in model order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectionJacobian<T: Scalar> {
    pub pixel: [T; 2],
    pub point: Matrix<T, 2, 3>,
    pub intrinsics: Matrix<T, 2, 8>,
}

/// Unit camera-frame direction and derivatives with respect to the pixel
/// and the eight calibration parameters in model order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BearingJacobian<T: Scalar> {
    pub bearing: Vec3<T>,
    pub pixel: Matrix<T, 3, 2>,
    pub intrinsics: Matrix<T, 3, 8>,
}
