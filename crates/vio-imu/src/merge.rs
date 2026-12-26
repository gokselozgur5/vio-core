use vio_math::{EstimatorScalar, Scalar, Vec3, VioError};

use crate::{MotionDelta, MotionIntegrator, MotionSample};

/// Why two increments cannot be composed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeError {
    /// The second interval starts after the first one ends.
    Gap { end_ns: i64, start_ns: i64 },
    /// The second interval starts before the first one ends.
    Overlap { end_ns: i64, start_ns: i64 },
    /// The intervals were integrated at different biases.
    BiasMismatch,
    /// The composed increment or its duration is not representable.
    Math(VioError),
}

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

    /// Returns the start and end timestamps in nanoseconds.
    pub fn span_ns(&self) -> (i64, i64) {
        (self.start_ns, self.end_ns)
    }

    /// Returns the gyroscope and accelerometer biases used to integrate.
    pub fn biases(&self) -> (Vec3<T>, Vec3<T>) {
        (self.gyro_bias, self.accel_bias)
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

            /// Composes this increment with the one that starts where it ends,
            /// as R = Ra Rb, v = va + Ra vb and p = pa + va dtb + Ra pb.
            /// Covariance and bias Jacobians are not composed. The readings at
            /// the shared timestamp are not compared.
            ///
            /// Returns `Gap` or `Overlap` for spans that are not adjacent,
            /// `BiasMismatch` for unequal biases, and `Math` if the result is
            /// not finite or its duration overflows.
            pub fn merge(&self, next: &Self) -> Result<Self, MergeError> {
                let (end_ns, start_ns) = (self.end_ns, next.start_ns);
                if start_ns > end_ns {
                    return Err(MergeError::Gap { end_ns, start_ns });
                }
                if start_ns < end_ns {
                    return Err(MergeError::Overlap { end_ns, start_ns });
                }
                if self.gyro_bias.into_rows() != next.gyro_bias.into_rows()
                    || self.accel_bias.into_rows() != next.accel_bias.into_rows()
                {
                    return Err(MergeError::BiasMismatch);
                }
                next.end_ns
                    .checked_sub(self.start_ns)
                    .ok_or(MergeError::Math(VioError::InvalidParameter))?;
                let dt = (next.end_ns - next.start_ns) as $scalar / 1_000_000_000.0;
                let (a, b) = (self.delta, next.delta);
                let turned_v = a.rotation.act(&b.velocity).map_err(MergeError::Math)?;
                let turned_p = a.rotation.act(&b.position).map_err(MergeError::Math)?;
                let (va, pa) = (a.velocity.into_rows(), a.position.into_rows());
                let (vb, pb) = (turned_v.into_rows(), turned_p.into_rows());
                let velocity: [[$scalar; 1]; 3] = core::array::from_fn(|i| [va[i][0] + vb[i][0]]);
                let position: [[$scalar; 1]; 3] =
                    core::array::from_fn(|i| [pa[i][0] + va[i][0] * dt + pb[i][0]]);
                if velocity.iter().chain(&position).any(|[v]| !v.is_finite()) {
                    return Err(MergeError::Math(VioError::NonFiniteInput));
                }
                Ok(Self {
                    delta: MotionDelta {
                        rotation: a.rotation.compose(&b.rotation).map_err(MergeError::Math)?,
                        velocity: Vec3::from_rows(velocity),
                        position: Vec3::from_rows(position),
                    },
                    end_ns: next.end_ns,
                    ..*self
                })
            }
        }
    };
}

impl_preintegrated!(f32);
impl_preintegrated!(f64);
