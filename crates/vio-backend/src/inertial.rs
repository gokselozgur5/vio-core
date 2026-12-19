use crate::{imu::difference, NavigationState};
use vio_imu::{ImuNoise, MotionDelta, MotionIntegrator, MotionSample};
use vio_math::{Cholesky, EstimatorScalar, Matrix, Scalar, So3, Vec3, VioError};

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
            fn corrected_delta(
                &self,
                start: &NavigationState<$scalar>,
            ) -> Result<MotionDelta<$scalar>, VioError> {
                let (gyro, accel) = self.motion.biases();
                let dbg = difference(start.gyro_bias, gyro);
                let dba = difference(start.accel_bias, accel);
                let nominal = self.motion.delta();
                let rotation = self
                    .motion
                    .rotation_gyro_bias_jacobian()
                    .checked_mul(&dbg)?;
                let correct = |value: Vec3<$scalar>,
                               gyro: Matrix<$scalar, 3, 3>,
                               accel: Matrix<$scalar, 3, 3>|
                 -> Result<Vec3<$scalar>, VioError> {
                    let value = value.into_rows();
                    let gyro = gyro.checked_mul(&dbg)?.into_rows();
                    let accel = accel.checked_mul(&dba)?.into_rows();
                    Ok(Vec3::from_rows(core::array::from_fn(|i| {
                        [value[i][0] + gyro[i][0] + accel[i][0]]
                    })))
                };
                Ok(MotionDelta {
                    rotation: nominal.rotation.compose(&So3::exp(&rotation)?)?,
                    velocity: correct(
                        nominal.velocity,
                        self.motion.velocity_gyro_bias_jacobian(),
                        self.motion.velocity_accel_bias_jacobian(),
                    )?,
                    position: correct(
                        nominal.position,
                        self.motion.position_gyro_bias_jacobian(),
                        self.motion.position_accel_bias_jacobian(),
                    )?,
                })
            }
        }
    };
}

impl_factor!(f32);
impl_factor!(f64);
