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
