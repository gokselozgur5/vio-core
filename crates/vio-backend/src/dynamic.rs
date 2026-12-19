use vio_imu::MotionDelta;
use vio_math::{Vec3, VioError};

/// A preintegrated interval between consecutive calibrated visual positions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicInterval {
    /// Start and end timestamps in nanoseconds on the visual clock.
    pub span_ns: [i64; 2],
    /// Bias-corrected increments expressed in the starting body frame.
    pub delta: MotionDelta<f64>,
}

/// Metric alignment in the visual world frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicEstimate {
    /// Meters per visual position unit.
    pub scale: f64,
    /// Gravitational acceleration in meters per second squared.
    pub gravity: Vec3<f64>,
}

/// Why a trajectory could not be aligned to the inertial measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynamicError {
    /// Position, interval, and output counts do not agree.
    LengthMismatch,
    /// Intervals must have positive, representable durations and be contiguous.
    InvalidSpan,
    /// A measurement or derived quantity is non-finite.
    NonFiniteMeasurement,
    /// The trajectory cannot separate metric scale from gravity.
    Unobservable,
    /// The fitted metric scale is zero or negative.
    NonPositiveScale,
    /// A rotation operation failed.
    Rotation(VioError),
}
