use vio_imu::MotionSample;
use vio_math::Scalar;

use crate::gravity::norm;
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
