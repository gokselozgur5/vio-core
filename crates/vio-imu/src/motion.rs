use core::ops::{Add, Div, Mul, Neg, Sub};
use vio_math::{EstimatorScalar, Matrix, Scalar, So3, Vec3, VioError};

use crate::interval::{check_angular_rate, interval_ns, LIMIT_ALLOWANCE};
use crate::{ImuNoise, MotionCovariance};

// Norm limits of a reading. The first one mirrors `check_angular_rate`.
const MAX_ANGULAR_RATE: f64 = 35.0;
const MAX_ACCELERATION: f64 = 160.0;

/// An IMU measurement at an integer nanosecond timestamp.
#[derive(Debug, Clone, Copy)]
pub struct MotionSample<T: Scalar = EstimatorScalar> {
    /// Nanoseconds relative to a common time origin.
    pub timestamp_ns: i64,
    /// Body-frame angular velocity in radians per second.
    pub angular_velocity: Vec3<T>,
    /// Body-frame specific force in meters per second squared.
    pub acceleration: Vec3<T>,
}

/// Preintegrated motion expressed relative to the starting body frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionDelta<T: Scalar = EstimatorScalar> {
    /// Rotation mapping the ending body frame into the starting body frame.
    pub rotation: So3<T>,
    /// Velocity increment in meters per second.
    pub velocity: Vec3<T>,
    /// Position increment in meters.
    pub position: Vec3<T>,
}

/// Accumulates motion using a fixed pair of body-frame bias estimates.
#[derive(Debug, Clone)]
pub struct MotionIntegrator<T: Scalar = EstimatorScalar> {
    delta: MotionDelta<T>,
    gyro_bias: Vec3<T>,
    accel_bias: Vec3<T>,
    last: Option<MotionSample<T>>,
    noise: Option<ImuNoise<T>>,
    covariance: MotionCovariance<T>,
    // Cross covariance of the state with the noise of the last sample, which
    // the next interval reads again.
    shared: Matrix<T, 9, 6>,
    // Whether a saturating call has already counted the reading in `last`.
    boundary_counted: bool,
    rotation_gyro_bias_jacobian: Matrix<T, 3, 3>,
    velocity_gyro_bias_jacobian: Matrix<T, 3, 3>,
    velocity_accel_bias_jacobian: Matrix<T, 3, 3>,
    position_gyro_bias_jacobian: Matrix<T, 3, 3>,
    position_accel_bias_jacobian: Matrix<T, 3, 3>,
}

impl<T: Scalar + From<u8>> MotionDelta<T> {
    /// Returns the rotation and translation increments of an empty interval.
    pub fn identity() -> Self {
        Self {
            rotation: So3::identity(),
            velocity: Vec3::zeros(),
            position: Vec3::zeros(),
        }
    }
}

impl<T: Scalar + From<u8>> MotionIntegrator<T> {
    /// Starts with zero increments and the supplied gyroscope and accelerometer biases.
    ///
    /// Returns `NonFiniteInput` if either bias has a non-finite component.
    pub fn new(gyro_bias: Vec3<T>, accel_bias: Vec3<T>) -> Result<Self, vio_math::VioError> {
        checked_vector(gyro_bias.into_rows())?;
        checked_vector(accel_bias.into_rows())?;
        Ok(Self {
            delta: MotionDelta::identity(),
            gyro_bias,
            accel_bias,
            last: None,
            noise: None,
            covariance: MotionCovariance::zero(),
            shared: Matrix::zeros(),
            boundary_counted: false,
            rotation_gyro_bias_jacobian: Matrix::zeros(),
            velocity_gyro_bias_jacobian: Matrix::zeros(),
            velocity_accel_bias_jacobian: Matrix::zeros(),
            position_gyro_bias_jacobian: Matrix::zeros(),
            position_accel_bias_jacobian: Matrix::zeros(),
        })
    }

    /// Starts an interval with fixed biases and per-sample measurement noise.
    ///
    /// The biases are treated as deterministic. The initial covariance is zero.
    pub fn with_noise(
        gyro_bias: Vec3<T>,
        accel_bias: Vec3<T>,
        noise: ImuNoise<T>,
    ) -> Result<Self, VioError> {
        let mut integrator = Self::new(gyro_bias, accel_bias)?;
        integrator.noise = Some(noise);
        Ok(integrator)
    }

    /// Returns preintegrated uncertainty. It starts at zero and is propagated
    /// when the integrator is constructed with measurement noise.
    ///
    /// It is clamped once at the end of each integration call. Negative
    /// eigenvalues of at most 16 machine epsilons of the scalar type times the
    /// largest entry magnitude may remain.
    pub fn covariance(&self) -> MotionCovariance<T> {
        self.covariance
    }

    /// Returns the current increments.
    pub fn delta(&self) -> MotionDelta<T> {
        self.delta
    }

    /// Derivative of the rotation increment with respect to gyroscope bias.
    ///
    /// Columns use a right tangent: a bias change applies
    /// `Exp(J * bias_change)` on the right of the nominal rotation.
    pub fn rotation_gyro_bias_jacobian(&self) -> Matrix<T, 3, 3> {
        self.rotation_gyro_bias_jacobian
    }

    /// Derivative of the starting-frame velocity increment with respect to accelerometer bias.
    pub fn velocity_accel_bias_jacobian(&self) -> Matrix<T, 3, 3> {
        self.velocity_accel_bias_jacobian
    }

    /// Derivative of the starting-frame velocity increment with respect to gyroscope bias.
    pub fn velocity_gyro_bias_jacobian(&self) -> Matrix<T, 3, 3> {
        self.velocity_gyro_bias_jacobian
    }

    /// Derivative of the starting-frame position increment with respect to accelerometer bias.
    pub fn position_accel_bias_jacobian(&self) -> Matrix<T, 3, 3> {
        self.position_accel_bias_jacobian
    }

    /// Derivative of the starting-frame position increment with respect to gyroscope bias.
    pub fn position_gyro_bias_jacobian(&self) -> Matrix<T, 3, 3> {
        self.position_gyro_bias_jacobian
    }

    /// Returns the gyroscope and accelerometer bias estimates, in that order.
    pub fn biases(&self) -> (Vec3<T>, Vec3<T>) {
        (self.gyro_bias, self.accel_bias)
    }

    /// Starts a new keyframe interval with the same bias estimates.
    pub fn reset(&mut self) {
        self.delta = MotionDelta::identity();
        self.last = None;
        self.covariance = MotionCovariance::zero();
        self.shared = Matrix::zeros();
        self.boundary_counted = false;
        self.rotation_gyro_bias_jacobian = Matrix::zeros();
        self.velocity_gyro_bias_jacobian = Matrix::zeros();
        self.velocity_accel_bias_jacobian = Matrix::zeros();
        self.position_gyro_bias_jacobian = Matrix::zeros();
        self.position_accel_bias_jacobian = Matrix::zeros();
    }
}

fn checked_vector<T: Scalar>(rows: [[T; 1]; 3]) -> Result<Vec3<T>, vio_math::VioError> {
    if rows.iter().all(|[value]| value.is_finite()) {
        Ok(Vec3::from_rows(rows))
    } else {
        Err(vio_math::VioError::NonFiniteInput)
    }
}

// Returns the reading scaled back to the limit if its norm is above it.
fn clamp_norm(reading: [f64; 3], limit: f64) -> Result<Option<[f64; 3]>, VioError> {
    if !reading.iter().all(|value| value.is_finite()) {
        return Err(VioError::NonFiniteInput);
    }
    let norm_squared: f64 = reading.iter().map(|value| value * value).sum();
    if norm_squared <= limit * limit * (1.0 + LIMIT_ALLOWANCE) {
        return Ok(None);
    }
    // Normalizing by the largest component keeps a huge reading finite.
    let largest = reading.iter().fold(0.0, |m: f64, value| m.max(value.abs()));
    let unit = reading.map(|value| value / largest);
    let length_squared: f64 = unit.iter().map(|value| value * value).sum();
    let length = vio_math::checked_sqrt(length_squared)?;
    Ok(Some(unit.map(|value| value / length * limit)))
}

fn mean<T>(left: [[T; 3]; 3], right: [[T; 3]; 3]) -> [[T; 3]; 3]
where
    T: Scalar + From<f32> + Add<Output = T> + Mul<Output = T>,
{
    let half = <T as From<f32>>::from(0.5);
    core::array::from_fn(|i| core::array::from_fn(|j| half * left[i][j] + half * right[i][j]))
}

impl<T> MotionIntegrator<T>
where
    T: Scalar
        + From<u8>
        + From<f32>
        + Into<f64>
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Neg<Output = T>,
{
    fn corrected_measurement(
        &self,
        sample: &MotionSample<T>,
    ) -> Result<(Vec3<T>, Vec3<T>), VioError> {
        let subtract_bias = |measurement: Vec3<T>, bias: Vec3<T>| {
            let measurement = measurement.into_rows();
            let bias = bias.into_rows();
            core::array::from_fn(|i| [measurement[i][0] - bias[i][0]])
        };
        let rate = subtract_bias(sample.angular_velocity, self.gyro_bias);
        check_angular_rate(rate.map(|[value]| [value.into()]))?;
        let acceleration = subtract_bias(sample.acceleration, self.accel_bias);
        let norm_squared: f64 = acceleration
            .iter()
            .map(|&[value]| {
                let value: f64 = value.into();
                value * value
            })
            .sum();
        if !norm_squared.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        if norm_squared > MAX_ACCELERATION * MAX_ACCELERATION * (1.0 + LIMIT_ALLOWANCE) {
            return Err(VioError::InvalidImuSample);
        }
        Ok((Vec3::from_rows(rate), Vec3::from_rows(acceleration)))
    }

    fn advance_translation_jacobians(
        velocity_jacobian: &mut [[T; 3]; 3],
        position_jacobian: &mut [[T; 3]; 3],
        negative_force_derivative: [[T; 3]; 3],
        dt: T,
    ) -> Result<(), VioError> {
        let half_dt = dt * <T as From<f32>>::from(0.5);
        for (row, force_row) in negative_force_derivative.iter().enumerate() {
            for (column, &force_entry) in force_row.iter().enumerate() {
                let velocity = &mut velocity_jacobian[row][column];
                let position = &mut position_jacobian[row][column];
                let dv = -force_entry * dt;
                *position = *position + (*velocity * dt + dv * half_dt);
                *velocity = *velocity + dv;
                if !position.is_finite() || !velocity.is_finite() {
                    return Err(VioError::NonFiniteInput);
                }
            }
        }
        Ok(())
    }

    fn advance(
        delta: MotionDelta<T>,
        increment: &So3<T>,
        acceleration: Vec3<T>,
        dt: T,
    ) -> Result<MotionDelta<T>, VioError> {
        let acceleration = acceleration.into_rows();
        let velocity = delta.velocity.into_rows();
        let position = delta.position.into_rows();
        let dv = acceleration.map(|[value]| [value * dt]);
        let half_dt = dt * <T as From<f32>>::from(0.5);
        Ok(MotionDelta {
            rotation: delta.rotation.compose(increment)?,
            velocity: checked_vector(core::array::from_fn(|i| [velocity[i][0] + dv[i][0]]))?,
            position: checked_vector(core::array::from_fn(|i| {
                [position[i][0] + (velocity[i][0] * dt + dv[i][0] * half_dt)]
            }))?,
        })
    }
}

macro_rules! impl_integrate {
    ($scalar:ty) => {
        impl MotionIntegrator<$scalar> {
            /// Accumulates motion over adjacent sample timestamps.
            ///
            /// Supply both boundaries. Each interval uses the measurements at
            /// both of its ends, so the final sample contributes too. Consecutive
            /// calls must share the boundary sample, identical in time and in
            /// both measurements, unless the state is reset.
            ///
            /// Rotation uses the mean of the two corrected rates. Each corrected
            /// specific force is rotated by the orientation at its own end, and
            /// the mean of the two is held constant. The rule is second order.
            /// Initial velocity and gravity are applied separately by the caller.
            ///
            /// Returns `InvalidImuSample` for fewer than two samples or a corrected
            /// angular rate norm above 35 rad/s or acceleration norm above 160 m/s²
            /// (both limits have a small allowance for rounding),
            /// `NonMonotonicTimestamp` for unordered pairs, and `InvalidParameter`
            /// for a mismatched boundary or interval overflow. On a continued
            /// call, a non-finite first sample fails the shared-boundary
            /// comparison and returns `InvalidParameter`. Otherwise, non-finite
            /// measurements or arithmetic return `NonFiniteInput`. Covariance
            /// conditioning can return `ConvergenceFailure`. Errors leave the
            /// accumulator unchanged.
            pub fn integrate(&mut self, samples: &[MotionSample<$scalar>]) -> Result<(), VioError> {
                self.accumulate(samples, None).map(drop)
            }

            /// Like `integrate`, but clamps a saturated reading instead of
            /// failing, and returns the number of clamped readings.
            ///
            /// A raw gyroscope or accelerometer reading above its limit, judged
            /// before the bias is subtracted, is scaled back to the limit along
            /// its direction. The noise added by every interval with a clamped
            /// reading at either end is multiplied by `inflation`. Only a
            /// boundary sample that the previous saturating call already counted
            /// is left out of the count.
            ///
            /// Returns `InvalidParameter` for an inflation that is below one or
            /// not finite. The other errors are those of `integrate`, except
            /// that the two limits do not cause `InvalidImuSample`.
            pub fn integrate_saturating(
                &mut self,
                samples: &[MotionSample<$scalar>],
                inflation: $scalar,
            ) -> Result<usize, VioError> {
                if !inflation.is_finite() || inflation < 1.0 {
                    return Err(VioError::InvalidParameter);
                }
                self.accumulate(samples, Some(inflation))
            }

            // The corrected rate and force, and the number of clamped readings.
            // An inflation selects clamping of the raw reading over rejection.
            fn measure(
                &self,
                sample: &MotionSample<$scalar>,
                inflation: Option<$scalar>,
            ) -> Result<(Vec3<$scalar>, Vec3<$scalar>, usize), VioError> {
                if inflation.is_none() {
                    let (rate, force) = self.corrected_measurement(sample)?;
                    return Ok((rate, force, 0));
                }
                let mut clamped = 0;
                let mut correct = |reading: Vec3<$scalar>, bias: Vec3<$scalar>, limit| {
                    let mut reading = reading.into_rows().map(|[value]| value);
                    #[allow(clippy::unnecessary_cast)]
                    if let Some(limited) = clamp_norm(reading.map(|value| value as f64), limit)? {
                        reading = limited.map(|value| value as $scalar);
                        clamped += 1;
                    }
                    let bias = bias.into_rows();
                    checked_vector(core::array::from_fn(|i| [reading[i] - bias[i][0]]))
                };
                let rate = correct(sample.angular_velocity, self.gyro_bias, MAX_ANGULAR_RATE)?;
                let force = correct(sample.acceleration, self.accel_bias, MAX_ACCELERATION)?;
                Ok((rate, force, clamped))
            }

            fn accumulate(
                &mut self,
                samples: &[MotionSample<$scalar>],
                inflation: Option<$scalar>,
            ) -> Result<usize, VioError> {
                if samples.len() < 2 {
                    return Err(VioError::InvalidImuSample);
                }
                // IEEE equality: signed zeros match and a NaN never does.
                if self.last.is_some_and(|last| {
                    let next = &samples[0];
                    last.timestamp_ns != next.timestamp_ns
                        || last.angular_velocity.into_rows() != next.angular_velocity.into_rows()
                        || last.acceleration.into_rows() != next.acceleration.into_rows()
                }) {
                    return Err(VioError::InvalidParameter);
                }

                let mut delta = self.delta;
                let mut covariance = self.covariance;
                let mut shared = self.shared;
                let mut rotation_jacobian = self.rotation_gyro_bias_jacobian;
                let mut velocity_jacobian = self.velocity_gyro_bias_jacobian.into_rows();
                let mut position_jacobian = self.position_gyro_bias_jacobian.into_rows();
                let mut accel_velocity = self.velocity_accel_bias_jacobian.into_rows();
                let mut accel_position = self.position_accel_bias_jacobian.into_rows();
                let mut count = 0;
                for (index, pair) in samples.windows(2).enumerate() {
                    let duration_ns = interval_ns(pair[0].timestamp_ns, pair[1].timestamp_ns)?;
                    let dt = duration_ns as $scalar / 1_000_000_000.0;
                    let (start_rate, start_force, start_clamped) =
                        self.measure(&pair[0], inflation)?;
                    let (end_rate, end_force, end_clamped) = self.measure(&pair[1], inflation)?;
                    if index == 0 && !self.boundary_counted {
                        count += start_clamped;
                    }
                    count += end_clamped;
                    let (start_rate, end_rate) = (start_rate.into_rows(), end_rate.into_rows());
                    let angle = Vec3::from_rows(core::array::from_fn(|i| {
                        [(0.5 * start_rate[i][0] + 0.5 * end_rate[i][0]) * dt]
                    }));
                    let increment = So3::exp(&angle)?;
                    let end_rotation = delta.rotation.compose(&increment)?;
                    let transport = increment.inverse().matrix();
                    let transported = transport.checked_mul(&rotation_jacobian)?;
                    let local = So3::right_jacobian(&angle)?.into_rows();
                    let mut rows = transported.into_rows();
                    for (row, local_row) in rows.iter_mut().zip(local) {
                        for (entry, local_entry) in row.iter_mut().zip(local_row) {
                            *entry -= dt * local_entry;
                            if !entry.is_finite() {
                                return Err(VioError::NonFiniteInput);
                            }
                        }
                    }
                    let end_jacobian = Matrix::from_rows(rows);

                    // The derivative of R * Exp(perturbation) * force uses the
                    // rotation and tangent at the end where the force was read.
                    let rotation = delta.rotation.matrix();
                    let end_matrix = end_rotation.matrix();
                    let force_skew = rotation.checked_mul(&start_force.skew()?)?;
                    let end_skew = end_matrix.checked_mul(&end_force.skew()?)?;
                    Self::advance_translation_jacobians(
                        &mut velocity_jacobian,
                        &mut position_jacobian,
                        mean(
                            force_skew.checked_mul(&rotation_jacobian)?.into_rows(),
                            end_skew.checked_mul(&end_jacobian)?.into_rows(),
                        ),
                        dt,
                    )?;

                    // Subtracting body-frame bias gives a force derivative of -R.
                    Self::advance_translation_jacobians(
                        &mut accel_velocity,
                        &mut accel_position,
                        mean(rotation.into_rows(), end_matrix.into_rows()),
                        dt,
                    )?;
                    rotation_jacobian = end_jacobian;
                    if let Some(noise) = &self.noise {
                        // Only this interval's own noise grows: the stored
                        // cross covariance stays that of the plain noise.
                        let factor = match inflation {
                            Some(factor) if start_clamped + end_clamped > 0 => factor,
                            _ => 1.0,
                        };
                        (covariance, shared) = covariance.propagate_interval(
                            &shared,
                            [rotation.into_rows(), end_matrix.into_rows()],
                            [force_skew.into_rows(), end_skew.into_rows()],
                            transport.into_rows(),
                            local,
                            dt,
                            &noise.scaled(factor)?,
                        )?;
                        let rows = shared.into_rows();
                        shared = Matrix::from_rows(rows.map(|row| row.map(|v| v / factor)));
                    }
                    let start_force = delta.rotation.act(&start_force)?.into_rows();
                    let end_force = end_rotation.act(&end_force)?.into_rows();
                    let force = checked_vector(core::array::from_fn(|i| {
                        [0.5 * start_force[i][0] + 0.5 * end_force[i][0]]
                    }))?;
                    delta = Self::advance(delta, &increment, force, dt)?;
                }

                // Propagation keeps the matrix semidefinite up to rounding,
                // so one clamp per call is enough.
                if self.noise.is_some() {
                    covariance = covariance.clamped()?;
                }

                self.delta = delta;
                self.covariance = covariance;
                self.shared = shared;
                self.rotation_gyro_bias_jacobian = rotation_jacobian;
                self.velocity_gyro_bias_jacobian = Matrix::from_rows(velocity_jacobian);
                self.position_gyro_bias_jacobian = Matrix::from_rows(position_jacobian);
                self.velocity_accel_bias_jacobian = Matrix::from_rows(accel_velocity);
                self.position_accel_bias_jacobian = Matrix::from_rows(accel_position);
                self.last = samples.last().copied();
                self.boundary_counted = inflation.is_some();
                Ok(count)
            }
        }
    };
}

impl_integrate!(f32);
impl_integrate!(f64);
