use vio_math::{EstimatorScalar, So3, Vec3, VioError};

/// An angular velocity measurement at an integer nanosecond timestamp.
#[derive(Debug, Clone, Copy)]
pub struct AngularSample {
    /// Nanoseconds relative to a common time origin.
    pub timestamp_ns: i64,
    /// Body-frame angular velocity in radians per second.
    pub angular_velocity: Vec3<EstimatorScalar>,
}

/// Integrates the angular increment between the first and last sample timestamps.
///
/// Include both keyframe boundaries in the slice. Each sample's rate is held
/// over the half-open interval ending at the next timestamp. The final sample
/// supplies only the end timestamp and can start the next keyframe interval.
/// Increments are composed on the right in timestamp order.
///
/// Returns `InvalidImuSample` for fewer than two samples or a used rate whose
/// norm exceeds 35 rad/s, `NonMonotonicTimestamp` for equal or decreasing
/// timestamps, and `InvalidParameter` for a duration that exceeds `i64::MAX`
/// nanoseconds. Non-finite rates return `NonFiniteInput`. Any error discards
/// the entire accumulated rotation.
pub fn integrate_angular_interval(
    samples: &[AngularSample],
) -> Result<So3<EstimatorScalar>, VioError> {
    if samples.len() < 2 {
        return Err(VioError::InvalidImuSample);
    }

    let mut rotation = So3::identity();
    for (start, end) in samples.iter().zip(samples.iter().skip(1)) {
        if end.timestamp_ns <= start.timestamp_ns {
            return Err(VioError::NonMonotonicTimestamp);
        }
        let duration_ns = end
            .timestamp_ns
            .checked_sub(start.timestamp_ns)
            .ok_or(VioError::InvalidParameter)?;
        let rate = start.angular_velocity.into_rows();
        if !rate.iter().all(|[value]| value.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        if rate.iter().map(|[value]| value * value).sum::<f64>() > 35.0 * 35.0 {
            return Err(VioError::InvalidImuSample);
        }
        let seconds = duration_ns as EstimatorScalar / 1_000_000_000.0;
        let increment = Vec3::from_rows(rate.map(|[value]| [value * seconds]));
        rotation = rotation.compose(&So3::exp(&increment)?)?;
    }
    Ok(rotation)
}
