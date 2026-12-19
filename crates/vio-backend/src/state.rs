use vio_imu::MotionIntegrator;
use vio_math::{EstimatorScalar, Scalar, Se3, Vec3, VioError};

/// A body-to-world pose, world-frame velocity, and body-frame IMU biases.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NavigationState<T: Scalar = EstimatorScalar> {
    pub pose: Se3<T>,
    pub velocity: Vec3<T>,
    pub gyro_bias: Vec3<T>,
    pub accel_bias: Vec3<T>,
}

impl<T: Scalar + From<u8>> NavigationState<T> {
    /// Starts preintegration at this state's bias estimates.
    pub fn motion_integrator(&self) -> Result<MotionIntegrator<T>, VioError> {
        MotionIntegrator::new(self.gyro_bias, self.accel_bias)
    }
}
