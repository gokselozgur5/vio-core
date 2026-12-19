use vio_math::{Scalar, Vec3};

use crate::StationaryError;

pub(crate) fn norm(vector: [f64; 3]) -> Result<f64, StationaryError> {
    if !vector.into_iter().all(f64::is_finite) {
        return Err(StationaryError::NonFiniteMeasurement);
    }
    let scale = vector.into_iter().map(f64::abs).fold(0.0, f64::max);
    if scale == 0.0 {
        return Ok(0.0);
    }
    let squared = vector.into_iter().map(|value| {
        let scaled = value / scale;
        scaled * scaled
    });
    let magnitude = scale * Scalar::sqrt(squared.sum::<f64>());
    if magnitude.is_finite() {
        Ok(magnitude)
    } else {
        Err(StationaryError::NonFiniteMeasurement)
    }
}

pub(crate) fn gravity_direction(
    force: [f64; 3],
    expected: f64,
    tolerance: f64,
) -> Result<Vec3<f64>, StationaryError> {
    let magnitude = norm(force)?;
    if magnitude == 0.0 || (magnitude - expected).abs() > tolerance {
        return Err(StationaryError::MotionDetected);
    }
    // At rest the accelerometer measures specific force opposite to gravity.
    Ok(Vec3::from_rows(force.map(|value| [-value / magnitude])))
}
