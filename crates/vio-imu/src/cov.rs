use vio_math::{EstimatorScalar, Matrix, Scalar, So3, Vec3, VioError};

/// Covariance of independent samples of body-frame angular rate and specific force.
///
/// The six coordinates are gyroscope XYZ followed by accelerometer XYZ. Entries
/// represent per-sample covariance, in squared measurement units, rather than
/// continuous-time noise density. Gyroscope and accelerometer errors within a
/// sample may be correlated.
#[derive(Debug, Clone, Copy)]
pub struct ImuNoise<T: Scalar = EstimatorScalar>(Matrix<T, 6, 6>);

impl<T: Scalar> ImuNoise<T> {
    /// Returns the per-sample covariance in body coordinates.
    pub fn covariance(&self) -> Matrix<T, 6, 6> {
        self.0
    }
}

impl<T: Scalar + From<u8>> ImuNoise<T> {
    /// Constructs independent noise from gyroscope XYZ and accelerometer XYZ variances.
    pub fn diagonal(variances: [T; 6]) -> Result<Self, VioError> {
        let mut rows = Matrix::<T, 6, 6>::zeros().into_rows();
        for (i, variance) in variances.into_iter().enumerate() {
            if !variance.is_finite() {
                return Err(VioError::NonFiniteInput);
            }
            if variance < T::from(0) {
                return Err(VioError::InvalidParameter);
            }
            rows[i][i] = variance;
        }
        Ok(Self(Matrix::from_rows(rows)))
    }
}
impl<T: Scalar + Into<f64>> ImuNoise<T> {
    /// Validates a finite, symmetric, positive semidefinite covariance.
    /// Returns `NonFiniteInput` for non-finite entries and `InvalidParameter`
    /// for asymmetry or a negative pivot beyond floating-point roundoff.
    pub fn new(covariance: Matrix<T, 6, 6>) -> Result<Self, VioError> {
        let mut rows = covariance.into_rows().map(|row| row.map(Into::into));
        if !rows.iter().flatten().all(|x| x.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        if rows != Matrix::from_rows(rows).transpose().into_rows() {
            return Err(VioError::InvalidParameter);
        }
        let scale = rows.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
        if scale != 0.0 {
            for x in rows.iter_mut().flatten() {
                *x /= scale;
            }
            validate_psd(rows)?;
        }
        Ok(Self(covariance))
    }
}

fn validate_psd(mut rows: [[f64; 6]; 6]) -> Result<(), VioError> {
    let tolerance = 32.0 * f64::EPSILON;
    for k in 0..6 {
        let pivot = (k..6).fold(k, |p, i| if rows[i][i] > rows[p][p] { i } else { p });
        rows.swap(k, pivot);
        for row in &mut rows {
            row.swap(k, pivot);
        }
        let diagonal = rows[k][k];
        if diagonal <= tolerance {
            if rows[k..]
                .iter()
                .all(|row| row[k..].iter().all(|x| x.abs() <= tolerance))
            {
                return Ok(());
            }
            return Err(VioError::InvalidParameter);
        }
        for i in k + 1..6 {
            for j in i..6 {
                rows[i][j] -= (rows[k][i] / diagonal) * rows[k][j];
                rows[j][i] = rows[i][j];
            }
        }
    }
    Ok(())
}

/// Uncertainty in right rotation tangent, starting-frame velocity, and
/// starting-frame position, with XYZ coordinates in each block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionCovariance<T: Scalar = EstimatorScalar>(Matrix<T, 9, 9>);

impl<T: Scalar + From<u8>> MotionCovariance<T> {
    /// Returns the uncertainty of an empty preintegration interval.
    pub fn zero() -> Self {
        Self(Matrix::zeros())
    }

    /// Returns the covariance in rotation, velocity, position order.
    pub fn matrix(&self) -> Matrix<T, 9, 9> {
        self.0
    }
}
macro_rules! impl_covariance {
    ($scalar:ty) => {
        impl MotionCovariance<$scalar> {
            /// Propagates one interval using the nominal starting rotation,
            /// corrected angular displacement and corrected body-frame force.
            /// The duration is in seconds and must be finite and positive.
            pub fn propagate_interval(
                &self,
                rotation: &So3<$scalar>,
                angle: &Vec3<$scalar>,
                force: &Vec3<$scalar>,
                dt: $scalar,
                noise: &ImuNoise<$scalar>,
            ) -> Result<Self, VioError> {
                if !dt.is_finite() {
                    return Err(VioError::NonFiniteInput);
                }
                if dt <= 0.0 {
                    return Err(VioError::InvalidParameter);
                }
                let rotation = rotation.matrix();
                let force_skew = rotation.checked_mul(&force.skew()?)?.into_rows();
                let body_to_start = rotation.into_rows();
                let transport = So3::<$scalar>::exp(angle)?.inverse().matrix().into_rows();
                let right = So3::<$scalar>::right_jacobian(angle)?.into_rows();
                let mut f = Matrix::<$scalar, 9, 9>::identity().into_rows();
                let mut g = Matrix::<$scalar, 9, 6>::zeros().into_rows();
                let half_dt = 0.5 * dt;
                for i in 0..3 {
                    f[6 + i][3 + i] = dt;
                    for j in 0..3 {
                        f[i][j] = transport[i][j];
                        f[3 + i][j] = -force_skew[i][j] * dt;
                        f[6 + i][j] = f[3 + i][j] * half_dt;
                        g[i][j] = right[i][j] * dt;
                        g[3 + i][3 + j] = body_to_start[i][j] * dt;
                        g[6 + i][3 + j] = g[3 + i][3 + j] * half_dt;
                    }
                }
                self.propagate(&Matrix::from_rows(f), &Matrix::from_rows(g), noise)
            }

            /// Applies a discrete state transition and sampled noise Jacobian.
            /// Returns `NonFiniteInput` for non-finite inputs or arithmetic.
            pub fn propagate(
                &self,
                transition: &Matrix<$scalar, 9, 9>,
                injection: &Matrix<$scalar, 9, 6>,
                noise: &ImuNoise<$scalar>,
            ) -> Result<Self, VioError> {
                let prior = transition
                    .checked_mul(&self.0)?
                    .checked_mul(&transition.transpose())?;
                let added = injection
                    .checked_mul(&noise.0)?
                    .checked_mul(&injection.transpose())?;
                let (prior, added) = (prior.into_rows(), added.into_rows());
                let rows = core::array::from_fn(|i| {
                    core::array::from_fn(|j| {
                        let (i, j) = (i.min(j), i.max(j));
                        (0.5 * prior[i][j] + 0.5 * prior[j][i])
                            + (0.5 * added[i][j] + 0.5 * added[j][i])
                    })
                });
                if !rows.iter().flatten().all(|x| x.is_finite()) {
                    return Err(VioError::NonFiniteInput);
                }
                Ok(Self(Matrix::from_rows(rows)))
            }
        }
    };
}

impl_covariance!(f32);
impl_covariance!(f64);
