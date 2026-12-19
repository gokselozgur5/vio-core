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

impl<T: Scalar + From<u8>> MotionIntegrator<T> {
    /// Starts with zero increments and the supplied gyroscope and accelerometer biases.
    ///
    /// Returns `NonFiniteInput` if either bias has a non-finite component.
    pub fn new(gyro_bias: Vec3<T>, accel_bias: Vec3<T>) -> Result<Self, vio_math::VioError> {
        checked_vector(gyro_bias.into_rows())?;
        checked_vector(accel_bias.into_rows())?;
        Ok(Self {
            delta: MotionDelta::identity(),
            gyro_bias,
            accel_bias,
            end_ns: None,
        })
    }

    /// Returns the current increments.
    pub fn delta(&self) -> MotionDelta<T> {
        self.delta
    }

    /// Returns the gyroscope and accelerometer bias estimates, in that order.
    pub fn biases(&self) -> (Vec3<T>, Vec3<T>) {
        (self.gyro_bias, self.accel_bias)
    }

    /// Starts a new keyframe interval with the same bias estimates.
    pub fn reset(&mut self) {
        self.delta = MotionDelta::identity();
        self.end_ns = None;
    }
}

fn checked_vector<T: Scalar>(rows: [[T; 1]; 3]) -> Result<Vec3<T>, vio_math::VioError> {
    if rows.iter().all(|[value]| value.is_finite()) {
        Ok(Vec3::from_rows(rows))
    } else {
        Err(vio_math::VioError::NonFiniteInput)
    }
}
