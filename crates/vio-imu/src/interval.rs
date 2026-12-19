use vio_math::{EstimatorScalar, Vec3};

/// An angular velocity measurement at an integer nanosecond timestamp.
#[derive(Debug, Clone, Copy)]
pub struct AngularSample {
    /// Nanoseconds relative to a common time origin.
    pub timestamp_ns: i64,
    /// Body-frame angular velocity in radians per second.
    pub angular_velocity: Vec3<EstimatorScalar>,
}
