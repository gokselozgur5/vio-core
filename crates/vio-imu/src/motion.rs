use core::ops::{Add, Div, Mul, Neg, Sub};
use vio_math::{EstimatorScalar, Matrix, Scalar, So3, Vec3, VioError};

use crate::interval::{check_angular_rate, interval_ns};
use crate::{ImuNoise, MotionCovariance};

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
    end_ns: Option<i64>,
    noise: Option<ImuNoise<T>>,
    covariance: MotionCovariance<T>,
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
            end_ns: None,
            noise: None,
            covariance: MotionCovariance::zero(),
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
        self.end_ns = None;
        self.covariance = MotionCovariance::zero();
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
        const MAX_ACCELERATION: f64 = 160.0;
        if norm_squared > MAX_ACCELERATION * MAX_ACCELERATION {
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
        body_acceleration: &Vec3<T>,
        dt: T,
    ) -> Result<MotionDelta<T>, VioError> {
        let acceleration = delta.rotation.act(body_acceleration)?.into_rows();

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
            /// Supply both boundaries. Each interval uses its first measurement
            /// and the final sample supplies only the end timestamp. Consecutive
            /// calls must share the boundary timestamp unless the state is reset.
            ///
            /// Corrected specific force is rotated using the interval's starting
            /// orientation, then held constant. Translation is exact for constant
            /// acceleration at fixed orientation and first-order under rotation.
            /// Initial velocity and gravity are applied separately by the caller.
            ///
            /// Returns `InvalidImuSample` for fewer than two samples or a corrected
            /// angular rate norm above 35 rad/s or acceleration norm above 160 m/s²,
            /// `NonMonotonicTimestamp` for unordered pairs, and `InvalidParameter`
            /// for a mismatched boundary or interval overflow. Non-finite
            /// measurements or arithmetic return `NonFiniteInput`. Covariance
            /// conditioning can return `ConvergenceFailure`. Errors leave the
            /// accumulator unchanged.
            pub fn integrate(&mut self, samples: &[MotionSample<$scalar>]) -> Result<(), VioError> {
                if samples.len() < 2 {
                    return Err(VioError::InvalidImuSample);
                }
                if self
                    .end_ns
                    .is_some_and(|end| end != samples[0].timestamp_ns)
                {
                    return Err(VioError::InvalidParameter);
                }

                let mut delta = self.delta;
                let mut covariance = self.covariance;
                let mut rotation_jacobian = self.rotation_gyro_bias_jacobian;
                let mut velocity_jacobian = self.velocity_gyro_bias_jacobian.into_rows();
                let mut position_jacobian = self.position_gyro_bias_jacobian.into_rows();
                let mut accel_velocity = self.velocity_accel_bias_jacobian.into_rows();
                let mut accel_position = self.position_accel_bias_jacobian.into_rows();
                for pair in samples.windows(2) {
                    let duration_ns = interval_ns(pair[0].timestamp_ns, pair[1].timestamp_ns)?;
                    let dt = duration_ns as $scalar / 1_000_000_000.0;
                    let (start_rate, acceleration) = self.corrected_measurement(&pair[0])?;
                    let (end_rate, _) = self.corrected_measurement(&pair[1])?;
                    let (start_rate, end_rate) = (start_rate.into_rows(), end_rate.into_rows());
                    let angle = Vec3::from_rows(core::array::from_fn(|i| {
                        [(0.5 * start_rate[i][0] + 0.5 * end_rate[i][0]) * dt]
                    }));
                    // The derivative of R * Exp(perturbation) * acceleration
                    // uses the interval's starting rotation and tangent.
                    let rotation = delta.rotation.matrix();
                    let force_skew = rotation.checked_mul(&acceleration.skew()?)?;
                    let force_derivative = force_skew.checked_mul(&rotation_jacobian)?.into_rows();
                    Self::advance_translation_jacobians(
                        &mut velocity_jacobian,
                        &mut position_jacobian,
                        force_derivative,
                        dt,
                    )?;

                    // Subtracting body-frame bias gives a force derivative of -R.
                    Self::advance_translation_jacobians(
                        &mut accel_velocity,
                        &mut accel_position,
                        rotation.into_rows(),
                        dt,
                    )?;

                    let increment = So3::exp(&angle)?;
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
                    rotation_jacobian = Matrix::from_rows(rows);
                    if let Some(noise) = &self.noise {
                        covariance = covariance.propagate_interval(
                            rotation.into_rows(),
                            force_skew.into_rows(),
                            transport.into_rows(),
                            local,
                            dt,
                            noise,
                        )?;
                    }
                    delta = Self::advance(delta, &increment, &acceleration, dt)?;
                }

                self.delta = delta;
                self.covariance = covariance;
                self.rotation_gyro_bias_jacobian = rotation_jacobian;
                self.velocity_gyro_bias_jacobian = Matrix::from_rows(velocity_jacobian);
                self.position_gyro_bias_jacobian = Matrix::from_rows(position_jacobian);
                self.velocity_accel_bias_jacobian = Matrix::from_rows(accel_velocity);
                self.position_accel_bias_jacobian = Matrix::from_rows(accel_position);
                self.end_ns = samples.last().map(|sample| sample.timestamp_ns);
                Ok(())
            }
        }
    };
}

impl_integrate!(f32);
impl_integrate!(f64);
