use vio_imu::{ImuNoise, MotionIntegrator, MotionSample};
use vio_math::{Cholesky, EstimatorScalar, Matrix, Scalar, Vec3, VioError};

/// A preintegrated IMU interval with independent motion and bias-change noise.
#[derive(Debug, Clone)]
pub struct InertialFactor<T: Scalar = EstimatorScalar> {
    motion: MotionIntegrator<T>,
    span_ns: [i64; 2],
    motion_noise: Cholesky<T, 9>,
    bias_noise: Cholesky<T, 6>,
}

macro_rules! impl_factor {
    ($scalar:ty) => {
        impl InertialFactor<$scalar> {
            /// Preintegrates samples using the supplied nominal body-frame biases.
            ///
            /// The bias covariance is for the entire interval, in gyroscope then
            /// accelerometer XYZ order. Both covariances must be positive definite.
            pub fn from_samples(
                samples: &[MotionSample<$scalar>],
                gyro_bias: Vec3<$scalar>,
                accel_bias: Vec3<$scalar>,
                noise: ImuNoise<$scalar>,
                bias_covariance: Matrix<$scalar, 6, 6>,
            ) -> Result<Self, VioError> {
                let [first, .., last] = samples else {
                    return Err(VioError::InvalidImuSample);
                };
                let mut motion = MotionIntegrator::with_noise(gyro_bias, accel_bias, noise)?;
                motion.integrate(samples)?;
                Ok(Self {
                    span_ns: [first.timestamp_ns, last.timestamp_ns],
                    motion_noise: Cholesky::factor(&motion.covariance().matrix(), 0.0)?,
                    bias_noise: Cholesky::factor(&bias_covariance, 0.0)?,
                    motion,
                })
            }
        }
    };
}

impl_factor!(f32);
impl_factor!(f64);
