use vio_math::{EstimatorScalar, Scalar, Vec3, VioError};

use crate::{MotionDelta, MotionIntegrator, MotionSample};

/// A motion increment together with its time span and bias reference.
#[derive(Debug, Clone, Copy)]
pub struct Preintegrated<T: Scalar = EstimatorScalar> {
    delta: MotionDelta<T>,
    start_ns: i64,
    end_ns: i64,
    gyro_bias: Vec3<T>,
    accel_bias: Vec3<T>,
}

impl<T: Scalar> Preintegrated<T> {
    /// Returns the increments relative to the body frame at the start.
    pub fn delta(&self) -> MotionDelta<T> {
        self.delta
    }
}

macro_rules! impl_preintegrated {
    ($scalar:ty) => {
        impl Preintegrated<$scalar> {
            /// Integrates one trace at the given gyroscope and accelerometer
            /// biases. Errors follow `MotionIntegrator::integrate`.
            pub fn integrate(
                samples: &[MotionSample<$scalar>],
                gyro_bias: Vec3<$scalar>,
                accel_bias: Vec3<$scalar>,
            ) -> Result<Self, VioError> {
                let mut integrator = MotionIntegrator::<$scalar>::new(gyro_bias, accel_bias)?;
                integrator.integrate(samples)?;
                Ok(Self {
                    delta: integrator.delta(),
                    start_ns: samples[0].timestamp_ns,
                    end_ns: samples[samples.len() - 1].timestamp_ns,
                    gyro_bias,
                    accel_bias,
                })
            }
        }
    };
}

impl_preintegrated!(f32);
impl_preintegrated!(f64);
