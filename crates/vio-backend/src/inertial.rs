use crate::{
    imu::{difference, relative_motion},
    state::KEYFRAME_STATE_DIM,
    whitening::whiten_inertial,
    NavigationState,
};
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
            /// accelerometer XYZ order, with no cross-covariance with motion.
            /// Both covariances must be positive definite. A rank-deficient
            /// covariance returns `VioError::SingularMatrix`.
            pub fn from_samples(
                samples: &[MotionSample<$scalar>],
                gyro_bias: Vec3<$scalar>,
                accel_bias: Vec3<$scalar>,
                noise: ImuNoise<$scalar>,
                bias_covariance: Matrix<$scalar, 6, 6>,
            ) -> Result<Self, VioError> {
                Self::build(samples, gyro_bias, accel_bias, noise, bias_covariance, None)
                    .map(|(factor, _)| factor)
            }

            /// Like [Self::from_samples], but clamps a saturated reading instead
            /// of failing, and also returns the number of clamped readings.
            ///
            /// The limits and the meaning of `inflation` are those of
            /// [MotionIntegrator::integrate_saturating]. The two limits no longer
            /// cause `VioError::InvalidImuSample`. An inflation that is below one
            /// or not finite returns `VioError::InvalidParameter`.
            pub fn from_samples_saturating(
                samples: &[MotionSample<$scalar>],
                gyro_bias: Vec3<$scalar>,
                accel_bias: Vec3<$scalar>,
                noise: ImuNoise<$scalar>,
                bias_covariance: Matrix<$scalar, 6, 6>,
                inflation: $scalar,
            ) -> Result<(Self, usize), VioError> {
                Self::build(
                    samples,
                    gyro_bias,
                    accel_bias,
                    noise,
                    bias_covariance,
                    Some(inflation),
                )
            }

            fn build(
                samples: &[MotionSample<$scalar>],
                gyro_bias: Vec3<$scalar>,
                accel_bias: Vec3<$scalar>,
                noise: ImuNoise<$scalar>,
                bias_covariance: Matrix<$scalar, 6, 6>,
                inflation: Option<$scalar>,
            ) -> Result<(Self, usize), VioError> {
                let [first, .., last] = samples else {
                    return Err(VioError::InvalidImuSample);
                };
                let mut motion = MotionIntegrator::with_noise(gyro_bias, accel_bias, noise)?;
                let clamped = match inflation {
                    Some(value) => motion.integrate_saturating(samples, value)?,
                    None => {
                        motion.integrate(samples)?;
                        0
                    }
                };
                // A single interval's position noise is a multiple of its
                // velocity noise, so its covariance is rank deficient.
                if samples.len() == 2 {
                    return Err(VioError::SingularMatrix);
                }
                let factor = Self {
                    span_ns: [first.timestamp_ns, last.timestamp_ns],
                    motion_noise: Cholesky::factor(&motion.covariance().matrix(), 0.0)?,
                    bias_noise: Cholesky::factor(&bias_covariance, 0.0)?,
                    motion,
                };
                Ok((factor, clamped))
            }

            /// Returns the whitened XYZ blocks in rotation, velocity, position,
            /// gyroscope bias and accelerometer bias order.
            ///
            /// Poses map body to world, gravity is in world coordinates in m/s²,
            /// and the keyframe timestamps must match the sample endpoints exactly.
            /// Rotation uses the right tangent of the bias-corrected increment.
            /// Bias correction is first order around the integration biases.
            /// A mismatched or overflowing span returns `VioError::InvalidParameter`.
            pub fn residual(
                &self,
                start: &NavigationState<$scalar>,
                end: &NavigationState<$scalar>,
                span_ns: [i64; 2],
                gravity: Vec3<$scalar>,
            ) -> Result<[$scalar; KEYFRAME_STATE_DIM], VioError> {
                if span_ns != self.span_ns {
                    return Err(VioError::InvalidParameter);
                }
                let duration_ns = span_ns[1]
                    .checked_sub(span_ns[0])
                    .ok_or(VioError::InvalidParameter)?;
                start.validate()?;
                end.validate()?;
                let predicted = relative_motion(start, end, gravity, duration_ns as $scalar / 1e9)?;
                let measured = self.corrected_delta(start)?;
                let motion = [
                    measured
                        .rotation
                        .inverse()
                        .compose(&predicted.rotation)?
                        .log(),
                    difference(predicted.velocity, measured.velocity),
                    difference(predicted.position, measured.position),
                ];
                let bias = [
                    difference(end.gyro_bias, start.gyro_bias),
                    difference(end.accel_bias, start.accel_bias),
                ];

                whiten_inertial(&self.motion_noise, &self.bias_noise, motion, bias)
            }

            /// Returns the squared norms of the whitened rotation, velocity,
            /// and position blocks in that order.
            ///
            /// Correlated components use the same lower-triangular whitening as
            /// [Self::residual]. The bias blocks do not contribute. An overflow
            /// while summing squares returns `VioError::NonFiniteInput`.
            pub fn residual_block_squared_norms(
                &self,
                start: &NavigationState<$scalar>,
                end: &NavigationState<$scalar>,
                span_ns: [i64; 2],
                gravity: Vec3<$scalar>,
            ) -> Result<[$scalar; 3], VioError> {
                let residual = self.residual(start, end, span_ns, gravity)?;
                let blocks = core::array::from_fn(|i| {
                    residual[3 * i..3 * i + 3]
                        .iter()
                        .map(|value| value * value)
                        .sum::<$scalar>()
                });
                if blocks.iter().any(|value| !value.is_finite()) {
                    return Err(VioError::NonFiniteInput);
                }
                Ok(blocks)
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

#[cfg(test)]
mod tests {
    use super::*;
    use vio_math::Se3;

    #[test]
    fn diagonal_motion_covariance_preserves_block_contributions() {
        let zero = Vec3::<f64>::zeros();
        let span = [0, 1_000_000_000];
        let samples = [span[0], 500_000_000, span[1]].map(|timestamp_ns| MotionSample {
            timestamp_ns,
            angular_velocity: zero,
            acceleration: zero,
        });
        let noise = ImuNoise::<f64>::diagonal([1.0; 6]).unwrap();
        let mut factor =
            InertialFactor::<f64>::from_samples(&samples, zero, zero, noise, Matrix::identity())
                .unwrap();
        // Use a diagonal interval covariance to isolate the three motion blocks.
        let variances = [0.25, 1.0, 1.0, 1.0, 4.0, 1.0, 1.0, 1.0, 16.0];
        let covariance = Matrix::from_rows(core::array::from_fn(|i| {
            let mut row = [0.0; 9];
            row[i] = variances[i];
            row
        }));
        factor.motion_noise = Cholesky::factor(&covariance, 0.0).unwrap();

        let start = NavigationState {
            pose: Se3::identity(),
            velocity: zero,
            gyro_bias: zero,
            accel_bias: zero,
        };
        let mut end = start;
        end.pose.rot = So3::exp(&Vec3::from_rows([[0.25], [0.0], [0.0]])).unwrap();
        end.velocity = Vec3::from_rows([[0.0], [3.0], [0.0]]);
        end.pose.trans = Vec3::from_rows([[0.0], [0.0], [8.0]]);
        end.gyro_bias = Vec3::from_rows([[5.0], [0.0], [0.0]]);
        let blocks = factor
            .residual_block_squared_norms(&start, &end, span, zero)
            .unwrap();
        for (actual, expected) in blocks.into_iter().zip([0.25, 2.25, 4.0]) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
}
