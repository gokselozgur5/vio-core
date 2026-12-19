use vio_imu::MotionSample;
use vio_math::{Scalar, Vec3};

use crate::gravity::{gravity_direction, norm};
use crate::{StationaryError, StationaryThresholds};

fn measurements<T: Scalar + Into<f64>>(sample: &MotionSample<T>) -> [[f64; 3]; 2] {
    [sample.acceleration, sample.angular_velocity]
        .map(|vector| vector.into_rows().map(|[value]| value.into()))
}

fn checked_means<T: Scalar + Into<f64>>(
    samples: &[MotionSample<T>],
    limits: &StationaryThresholds,
) -> Result<[[f64; 3]; 2], StationaryError> {
    let mut means = [[0.0; 3]; 2];
    for (index, sample) in samples.iter().enumerate() {
        let values = measurements(sample);
        if !values.iter().flatten().copied().all(f64::is_finite) {
            return Err(StationaryError::NonFiniteMeasurement);
        }
        if norm(values[1])? > limits.max_angular_speed {
            return Err(StationaryError::MotionDetected);
        }
        for (mean, value) in means.iter_mut().flatten().zip(values.into_iter().flatten()) {
            *mean += (value - *mean) / (index + 1) as f64;
        }
    }
    let deviation_limits = [limits.max_accel_deviation, limits.max_gyro_deviation];
    for sample in samples {
        for ((value, mean), limit) in measurements(sample)
            .into_iter()
            .zip(means)
            .zip(deviation_limits)
        {
            let residual = core::array::from_fn(|axis| value[axis] - mean[axis]);
            if norm(residual)? > limit {
                return Err(StationaryError::MotionDetected);
            }
        }
    }
    Ok(means)
}

/// Estimates expressed in the IMU body frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StationaryEstimate {
    /// Unit vector pointing down, opposite to the mean specific force.
    pub gravity_direction: Vec3<f64>,
    /// Mean measured angular velocity in radians per second.
    pub gyro_bias: Vec3<f64>,
}

/// Estimates gravity direction and gyro bias from a candidate stationary interval.
///
/// Samples contribute equally to the means. Both input precisions use double
/// precision for the calculations and estimates. Accelerometer bias is assumed
/// negligible for tilt estimation. Gravity constrains tilt and leaves global yaw
/// unobservable, including when the IMU is inverted.
pub fn initialize_stationary<T: Scalar + Into<f64>>(
    samples: &[MotionSample<T>],
    limits: &StationaryThresholds,
) -> Result<StationaryEstimate, StationaryError> {
    limits.validate()?;
    crate::initialization::check_support(
        samples,
        limits.min_samples,
        limits.min_duration_ns,
        limits.max_gap_ns,
    )?;
    let [force, rate] = checked_means(samples, limits)?;
    Ok(StationaryEstimate {
        gravity_direction: gravity_direction(
            force,
            limits.gravity_magnitude,
            limits.gravity_tolerance,
        )?,
        gyro_bias: Vec3::from_rows(rate.map(|value| [value])),
    })
}
