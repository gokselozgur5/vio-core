use vio_math::{EstimatorScalar, Scalar, VioError};

use crate::MotionSample;

/// Body axes that met their sensor limit, in x, y, z order.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SaturationFlags {
    pub gyro: [bool; 3],
    pub accel: [bool; 3],
}

/// Collects clipped inertial axes between keyframes.
#[derive(Debug, Clone)]
pub struct SaturationMonitor<T: Scalar = EstimatorScalar> {
    gyro_limit: T,
    accel_limit: T,
    flags: SaturationFlags,
}

impl<T: Scalar> SaturationMonitor<T> {
    /// Returns `InvalidParameter` unless both limits (rad/s, m/s^2) are finite and positive.
    pub fn new(gyro_limit: T, accel_limit: T) -> Result<Self, VioError> {
        let valid = |limit: T| limit.is_finite() && limit > T::ZERO;
        if !valid(gyro_limit) || !valid(accel_limit) {
            return Err(VioError::InvalidParameter);
        }
        Ok(Self {
            gyro_limit,
            accel_limit,
            flags: SaturationFlags::default(),
        })
    }

    /// Flags every axis whose magnitude reaches its limit, before bias removal.
    pub fn observe(&mut self, sample: &MotionSample<T>) {
        let gyro = sample.angular_velocity.into_rows();
        let accel = sample.acceleration.into_rows();
        for axis in 0..3 {
            self.flags.gyro[axis] |= gyro[axis][0].abs() >= self.gyro_limit;
            self.flags.accel[axis] |= accel[axis][0].abs() >= self.accel_limit;
        }
    }

    /// Returns the axes flagged since the last reset.
    pub fn flags(&self) -> SaturationFlags {
        self.flags
    }

    /// Clears the flags; call this at each new keyframe.
    pub fn reset(&mut self) {
        self.flags = SaturationFlags::default();
    }
}
