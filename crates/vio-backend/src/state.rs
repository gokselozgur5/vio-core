use vio_imu::MotionIntegrator;
use vio_math::{EstimatorScalar, Scalar, Se3, Vec3, VioError};

/// Tangent columns of one keyframe.
pub const KEYFRAME_STATE_DIM: usize = 15;

// First column of each XYZ block, in the order of the right update.
pub(crate) const POSITION_OFFSET: usize = 0;
pub(crate) const ROTATION_OFFSET: usize = POSITION_OFFSET + 3;
pub(crate) const VELOCITY_OFFSET: usize = ROTATION_OFFSET + 3;
pub(crate) const GYRO_BIAS_OFFSET: usize = VELOCITY_OFFSET + 3;
pub(crate) const ACCEL_BIAS_OFFSET: usize = GYRO_BIAS_OFFSET + 3;
const _: () = assert!(ACCEL_BIAS_OFFSET + 3 == KEYFRAME_STATE_DIM);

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

impl<T: Scalar> NavigationState<T> {
    pub(crate) fn validate(&self) -> Result<(), VioError> {
        let vectors = [
            self.pose.trans,
            self.velocity,
            self.gyro_bias,
            self.accel_bias,
        ];
        if vectors
            .into_iter()
            .flat_map(|vector| vector.into_rows())
            .all(|[value]| value.is_finite())
        {
            Ok(())
        } else {
            Err(VioError::NonFiniteInput)
        }
    }
}
