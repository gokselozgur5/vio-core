use vio_math::{EstimatorScalar, Matrix, Scalar, Vec3, VioError};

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
    // Named after the `MotionIntegrator` accessors that fill them.
    rotation_gyro: Matrix<T, 3, 3>,
    velocity_gyro: Matrix<T, 3, 3>,
    position_gyro: Matrix<T, 3, 3>,
    velocity_accel: Matrix<T, 3, 3>,
    position_accel: Matrix<T, 3, 3>,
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

    /// Derivative of the rotation increment with respect to gyroscope bias,
    /// as a right tangent.
    pub fn rotation_gyro_bias_jacobian(&self) -> Matrix<T, 3, 3> {
        self.rotation_gyro
    }

    /// Derivative of the velocity increment with respect to gyroscope bias.
    pub fn velocity_gyro_bias_jacobian(&self) -> Matrix<T, 3, 3> {
        self.velocity_gyro
    }

    /// Derivative of the position increment with respect to gyroscope bias.
    pub fn position_gyro_bias_jacobian(&self) -> Matrix<T, 3, 3> {
        self.position_gyro
    }

    /// Derivative of the velocity increment with respect to accelerometer bias.
    pub fn velocity_accel_bias_jacobian(&self) -> Matrix<T, 3, 3> {
        self.velocity_accel
    }

    /// Derivative of the position increment with respect to accelerometer bias.
    pub fn position_accel_bias_jacobian(&self) -> Matrix<T, 3, 3> {
        self.position_accel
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
                    rotation_gyro: integrator.rotation_gyro_bias_jacobian(),
                    velocity_gyro: integrator.velocity_gyro_bias_jacobian(),
                    position_gyro: integrator.position_gyro_bias_jacobian(),
                    velocity_accel: integrator.velocity_accel_bias_jacobian(),
                    position_accel: integrator.position_accel_bias_jacobian(),
                })
            }

            /// Composes this increment with the one that starts where it ends,
            /// as R = Ra Rb, v = va + Ra vb and p = pa + va dtb + Ra pb.
            /// With `Ja` and `Jb` the bias Jacobians of the two intervals, the
            /// rotation one is Rb^T JRa + JRb, the velocity ones are
            /// Jva + Ra Jvb and the position ones Jpa + Jva dtb + Ra Jpb. The
            /// gyroscope velocity and position ones also subtract
            /// `Ra [vb] JRa` and `Ra [pb] JRa`. Covariance is not composed. The
            /// readings at the shared timestamp are not compared.
            ///
            /// Returns `Gap` or `Overlap` for spans that are not adjacent,
            /// `BiasMismatch` for unequal biases, and `Math` if the increments
            /// or Jacobians are not finite or the duration overflows.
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
                let math = MergeError::Math;
                let ra = a.rotation.matrix();
                let turned = |jb: &Matrix<$scalar, 3, 3>| ra.checked_mul(jb).map_err(math);
                // Ra [x] JRa: how a change of the first rotation moves `x`.
                let skewed = |x: Vec3<$scalar>| {
                    let ra_skew = turned(&x.skew().map_err(math)?)?;
                    ra_skew.checked_mul(&self.rotation_gyro).map_err(math)
                };
                let jva_gyro = self.velocity_gyro.into_rows();
                let jva_accel = self.velocity_accel.into_rows();
                let sum = |f: &dyn Fn(usize, usize) -> $scalar| {
                    let rows: [[$scalar; 3]; 3] =
                        core::array::from_fn(|i| core::array::from_fn(|j| f(i, j)));
                    if rows.iter().flatten().any(|v| !v.is_finite()) {
                        return Err(math(VioError::NonFiniteInput));
                    }
                    Ok(Matrix::from_rows(rows))
                };
                let rb_inverse = b.rotation.inverse().matrix();
                let jra = rb_inverse.checked_mul(&self.rotation_gyro).map_err(math)?;
                let (jra, jrb) = (jra.into_rows(), next.rotation_gyro.into_rows());
                let rotation_gyro = sum(&|i, j| jra[i][j] + jrb[i][j])?;
                let jvb = turned(&next.velocity_gyro)?.into_rows();
                let skew = skewed(b.velocity)?.into_rows();
                let velocity_gyro = sum(&|i, j| jva_gyro[i][j] + jvb[i][j] - skew[i][j])?;
                let jpa = self.position_gyro.into_rows();
                let jpb = turned(&next.position_gyro)?.into_rows();
                let skew = skewed(b.position)?.into_rows();
                let position_gyro =
                    sum(&|i, j| jpa[i][j] + jva_gyro[i][j] * dt + jpb[i][j] - skew[i][j])?;
                let jvb = turned(&next.velocity_accel)?.into_rows();
                let velocity_accel = sum(&|i, j| jva_accel[i][j] + jvb[i][j])?;
                let jpa = self.position_accel.into_rows();
                let jpb = turned(&next.position_accel)?.into_rows();
                let position_accel = sum(&|i, j| jpa[i][j] + jva_accel[i][j] * dt + jpb[i][j])?;
                Ok(Self {
                    rotation_gyro,
                    velocity_gyro,
                    position_gyro,
                    velocity_accel,
                    position_accel,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn interval(seconds: [i64; 2]) -> Preintegrated<f64> {
        let vector = |v: [f64; 3]| Vec3::from_rows(v.map(|x| [x]));
        let samples = seconds.map(|s| MotionSample {
            timestamp_ns: s * 1_000_000_000,
            angular_velocity: vector([0.1, 0.0, 0.0]),
            acceleration: vector([1.0, 2.0, 3.0]),
        });
        let zero = vector([0.0; 3]);
        Preintegrated::<f64>::integrate(&samples, zero, zero).unwrap()
    }

    #[test]
    fn rejects_each_nonfinite_composed_jacobian() {
        type Field = fn(&mut Preintegrated<f64>) -> &mut Matrix<f64, 3, 3>;
        // Entries are fractions of `f64::MAX` small enough that every matrix
        // product stays finite, so only the sum of both sides overflows.
        let fields: [(&str, Field, f64, f64); 5] = [
            ("rotation_gyro", |p| &mut p.rotation_gyro, 1e-3, 1.0),
            ("velocity_gyro", |p| &mut p.velocity_gyro, 0.7, 0.7),
            ("position_gyro", |p| &mut p.position_gyro, 0.7, 0.7),
            ("velocity_accel", |p| &mut p.velocity_accel, 0.7, 0.7),
            ("position_accel", |p| &mut p.position_accel, 0.7, 0.7),
        ];
        let (a, b) = (interval([0, 4]), interval([4, 8]));
        assert!(a.merge(&b).is_ok());
        let expected = MergeError::Math(VioError::NonFiniteInput);
        for (name, field, first, second) in fields {
            let (mut a, mut b) = (a, b);
            let huge = |part: f64| Matrix::from_rows([[part * f64::MAX; 3]; 3]);
            (*field(&mut a), *field(&mut b)) = (huge(first), huge(second));
            assert_eq!(a.merge(&b).unwrap_err(), expected, "{name}");
        }
    }
}
