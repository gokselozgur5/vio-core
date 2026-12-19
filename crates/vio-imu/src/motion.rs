use vio_math::{EstimatorScalar, Scalar, So3, Vec3};

/// An IMU measurement at an integer nanosecond timestamp.
#[derive(Debug, Clone, Copy)]
pub struct MotionSample<T: Scalar = EstimatorScalar> {
    /// Nanoseconds relative to a common time origin.
    pub timestamp_ns: i64,
    /// Body-frame angular velocity in radians per second.
    pub angular_velocity: Vec3<T>,
    /// Body-frame specific force in meters per second squared.
    pub acceleration: Vec3<T>,
}

/// Preintegrated motion expressed relative to the starting body frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionDelta<T: Scalar = EstimatorScalar> {
    /// Rotation mapping the ending body frame into the starting body frame.
    pub rotation: So3<T>,
    /// Velocity increment in meters per second.
    pub velocity: Vec3<T>,
    /// Position increment in meters.
    pub position: Vec3<T>,
}

/// Accumulates motion using a fixed pair of body-frame bias estimates.
#[derive(Debug, Clone)]
pub struct MotionIntegrator<T: Scalar = EstimatorScalar> {
    delta: MotionDelta<T>,
    gyro_bias: Vec3<T>,
    accel_bias: Vec3<T>,
    end_ns: Option<i64>,
}

impl<T: Scalar + From<u8>> MotionDelta<T> {
    /// Returns the rotation and translation increments of an empty interval.
    pub fn identity() -> Self {
        Self {
            rotation: So3::identity(),
            velocity: Vec3::zeros(),
            position: Vec3::zeros(),
        }
    }
}
