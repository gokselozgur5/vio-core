use vio_imu::MotionSample;
use vio_math::Scalar;

/// Why a stationary interval could not be used for initialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StationaryError {
    InvalidThresholds,
    /// The sample count, duration, or coverage is inadequate.
    InsufficientSupport,
    NonMonotonicTimestamp,
    TimestampOverflow,
    /// A measurement or derived quantity is non-finite.
    NonFiniteMeasurement,
    /// The interval violates a gravity, scatter, or angular rate limit.
    MotionDetected,
}

pub(crate) fn check_support<T: Scalar>(
    samples: &[MotionSample<T>],
    min_samples: usize,
    min_duration_ns: i64,
    max_gap_ns: i64,
) -> Result<(), StationaryError> {
    if samples.len() < min_samples {
        return Err(StationaryError::InsufficientSupport);
    }
    for pair in samples.windows(2) {
        if pair[1].timestamp_ns <= pair[0].timestamp_ns {
            return Err(StationaryError::NonMonotonicTimestamp);
        }
        let gap = pair[1]
            .timestamp_ns
            .checked_sub(pair[0].timestamp_ns)
            .ok_or(StationaryError::TimestampOverflow)?;
        if gap > max_gap_ns {
            return Err(StationaryError::InsufficientSupport);
        }
    }
    let end = samples[samples.len() - 1].timestamp_ns;
    let duration = end
        .checked_sub(samples[0].timestamp_ns)
        .ok_or(StationaryError::TimestampOverflow)?;
    if duration < min_duration_ns {
        return Err(StationaryError::InsufficientSupport);
    }
    Ok(())
}

/// Support and motion limits for stationary initialization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StationaryThresholds {
    /// Minimum number of samples, at least two.
    pub min_samples: usize,
    /// Minimum elapsed time in nanoseconds.
    pub min_duration_ns: i64,
    /// Maximum time between adjacent samples in nanoseconds.
    pub max_gap_ns: i64,
    /// Expected local gravity magnitude in meters per second squared.
    pub gravity_magnitude: f64,
    /// Allowed error in the mean specific force magnitude, in acceleration units.
    pub gravity_tolerance: f64,
    /// Maximum Euclidean deviation from the mean force, in acceleration units.
    pub max_accel_deviation: f64,
    /// Maximum Euclidean deviation from the mean rate, in radians per second.
    pub max_gyro_deviation: f64,
    /// Maximum raw angular speed in radians per second, including bias.
    pub max_angular_speed: f64,
}

impl StationaryThresholds {
    pub(crate) fn validate(&self) -> Result<(), StationaryError> {
        let limits = [
            self.gravity_tolerance,
            self.max_accel_deviation,
            self.max_gyro_deviation,
            self.max_angular_speed,
        ];
        if self.min_samples < 2
            || self.min_duration_ns <= 0
            || self.max_gap_ns <= 0
            || !self.gravity_magnitude.is_finite()
            || self.gravity_magnitude <= self.gravity_tolerance
            || !limits
                .into_iter()
                .all(|value| value.is_finite() && value >= 0.0)
        {
            return Err(StationaryError::InvalidThresholds);
        }
        Ok(())
    }
}
