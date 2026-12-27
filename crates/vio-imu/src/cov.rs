use vio_math::{EstimatorScalar, Matrix, Scalar, VioError};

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

impl<T: Scalar + core::ops::Mul<Output = T>> ImuNoise<T> {
    // Scaling by a positive factor keeps a validated covariance valid, so the
    // rounded entries are not checked for semidefiniteness again.
    pub(crate) fn scaled(&self, factor: T) -> Result<Self, VioError> {
        let scale = |row: [T; 6]| row.map(|value| value * factor);
        let rows = self.0.into_rows().map(scale);
        if !rows.iter().flatten().all(|value| value.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(Self(Matrix::from_rows(rows)))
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
        let mut deviations = [0.0; 6];
        for (i, deviation) in deviations.iter_mut().enumerate() {
            *deviation = vio_math::checked_sqrt(rows[i][i])?;
        }
        // Check PSD in correlation coordinates so a large variance cannot
        // mask invalid covariance on a smaller axis.
        for (i, &left) in deviations.iter().enumerate() {
            for (j, &right) in deviations.iter().enumerate().skip(i) {
                let value = rows[i][j];
                if value == 0.0 {
                    continue;
                }
                if left == 0.0 || right == 0.0 {
                    return Err(VioError::InvalidParameter);
                }
                let correlation = (value / left.max(right)) / left.min(right);
                if correlation.abs() > 1.0 + 32.0 * f64::EPSILON {
                    return Err(VioError::InvalidParameter);
                }
                rows[i][j] = correlation;
                rows[j][i] = correlation;
            }
        }
        validate_psd(rows)?;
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
    ($scalar:ty, $narrow:expr) => {
        impl MotionCovariance<$scalar> {
            // The two boundary samples of an interval carry independent noise.
            // The first one already entered the state through the previous
            // interval, so `shared` holds that correlation. Also returns the
            // correlation with the second sample for the next interval.
            #[allow(clippy::too_many_arguments)]
            pub(crate) fn propagate_interval(
                &self,
                shared: &Matrix<$scalar, 9, 6>,
                body_to_start: [[[$scalar; 3]; 3]; 2],
                force_skew: [[[$scalar; 3]; 3]; 2],
                transport: [[$scalar; 3]; 3],
                right: [[$scalar; 3]; 3],
                dt: $scalar,
                noise: &ImuNoise<$scalar>,
            ) -> Result<(Self, Matrix<$scalar, 9, 6>), VioError> {
                let mut f = Matrix::<$scalar, 9, 9>::identity().into_rows();
                let mut g = [Matrix::<$scalar, 9, 6>::zeros().into_rows(); 2];
                let half_dt = 0.5 * dt;
                let [start_skew, end_skew] = force_skew.map(Matrix::from_rows);
                let carried = end_skew.checked_mul(&Matrix::from_rows(transport))?;
                let turned = end_skew.checked_mul(&Matrix::from_rows(right))?;
                let (carried, turned) = (carried.into_rows(), turned.into_rows());
                let start_skew = start_skew.into_rows();
                for i in 0..3 {
                    f[6 + i][3 + i] = dt;
                    for j in 0..3 {
                        f[i][j] = transport[i][j];
                        f[3 + i][j] = -(start_skew[i][j] + carried[i][j]) * half_dt;
                        f[6 + i][j] = f[3 + i][j] * half_dt;
                        for (g, rotation) in g.iter_mut().zip(body_to_start) {
                            g[i][j] = right[i][j] * half_dt;
                            g[3 + i][j] = -turned[i][j] * half_dt * half_dt;
                            g[3 + i][3 + j] = rotation[i][j] * half_dt;
                            g[6 + i][j] = g[3 + i][j] * half_dt;
                            g[6 + i][3 + j] = g[3 + i][3 + j] * half_dt;
                        }
                    }
                }
                let f = Matrix::from_rows(f);
                let [start, end] = g.map(Matrix::from_rows);
                let cross = f.checked_mul(shared)?.checked_mul(&start.transpose())?;
                let end_noise = end.checked_mul(&noise.0)?;
                let parts = [
                    f.checked_mul(&self.0)?.checked_mul(&f.transpose())?,
                    cross,
                    cross.transpose(),
                    start
                        .checked_mul(&noise.0)?
                        .checked_mul(&start.transpose())?,
                    end_noise.checked_mul(&end.transpose())?,
                ];
                Ok((Self::summed(&parts.map(Matrix::into_rows))?, end_noise))
            }

            /// Applies a discrete state transition and sampled noise Jacobian.
            ///
            /// Symmetrizes the result and clamps negative eigenvalues to zero.
            /// Returns `NonFiniteInput` if the inputs or arithmetic overflow
            /// or are otherwise non-finite, and `ConvergenceFailure` if spectral
            /// conditioning exceeds its iteration limit.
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
                Self::conditioned(&[prior.into_rows(), added.into_rows()])
            }

            // Sums the parts, then symmetrizes and clamps the spectrum.
            fn conditioned(parts: &[[[$scalar; 9]; 9]]) -> Result<Self, VioError> {
                Self::summed(parts)?.clamped_beyond(0.0)
            }

            // Sums and symmetrizes the parts, leaving the spectrum as it is.
            fn summed(parts: &[[[$scalar; 9]; 9]]) -> Result<Self, VioError> {
                let rows: [[$scalar; 9]; 9] = core::array::from_fn(|i| {
                    core::array::from_fn(|j| {
                        let (i, j) = (i.min(j), i.max(j));
                        parts
                            .iter()
                            .map(|part| 0.5 * part[i][j] + 0.5 * part[j][i])
                            .sum()
                    })
                });
                Self::finite(rows)
            }

            // Returns the covariance with its negative eigenvalues set to zero.
            // Those within rounding of zero stay: rebuilding the matrix for them
            // would make the result depend on how the samples were split.
            pub(crate) fn clamped(&self) -> Result<Self, VioError> {
                self.clamped_beyond(16.0 * f64::from(<$scalar>::EPSILON))
            }

            // The tolerance is relative to the largest entry.
            fn clamped_beyond(&self, tolerance: f64) -> Result<Self, VioError> {
                let rows = self.0.into_rows().map(|row| row.map(Into::into));
                Self::finite(clamp_spectrum(rows, tolerance)?.map(|row| row.map($narrow)))
            }

            fn finite(rows: [[$scalar; 9]; 9]) -> Result<Self, VioError> {
                if !rows.iter().flatten().all(|x| x.is_finite()) {
                    return Err(VioError::NonFiniteInput);
                }
                Ok(Self(Matrix::from_rows(rows)))
            }
        }
    };
}

impl_covariance!(f32, |x| x as f32);
impl_covariance!(f64, core::convert::identity);

// Jacobi diagonalization of the symmetric covariance in normalized coordinates.
fn clamp_spectrum(rows: [[f64; 9]; 9], tolerance: f64) -> Result<[[f64; 9]; 9], VioError> {
    if !rows.iter().flatten().all(|x| x.is_finite()) {
        return Err(VioError::NonFiniteInput);
    }
    let max_abs = |m: f64, x: &f64| m.max(x.abs());
    let scale = rows.iter().flatten().fold(f64::MIN_POSITIVE, max_abs);
    let mut a = rows.map(|row| row.map(|x| x / scale));
    let mut basis = Matrix::<f64, 9, 9>::identity().into_rows();
    for _ in 0..512 {
        let (mut p, mut q) = (0, 1);
        for (i, row) in a.iter().enumerate() {
            for (j, x) in row.iter().enumerate().skip(i + 1) {
                if x.abs() > a[p][q].abs() {
                    (p, q) = (i, j);
                }
            }
        }
        if a[p][q].abs() <= f64::EPSILON {
            let eigenvalues = core::array::from_fn::<_, 9, _>(|i| a[i][i]);
            if eigenvalues.iter().all(|&x| x >= -tolerance) {
                return Ok(rows);
            }
            return Ok(core::array::from_fn(|i| {
                core::array::from_fn(|j| {
                    let (i, j) = (i.min(j), i.max(j));
                    let dot = |k: usize| basis[k][i] * basis[k][j] * eigenvalues[k].max(0.0);
                    (0..9).map(dot).sum::<f64>() * scale
                })
            }));
        }
        let angle = 0.5 * Scalar::atan2(2.0 * a[p][q], a[p][p] - a[q][q]);
        let (s, c) = Scalar::sin_cos(angle);
        let rotate = |x, y| (c * x + s * y, c * y - s * x);
        for row in &mut a {
            (row[p], row[q]) = rotate(row[p], row[q]);
        }
        for i in 0..9 {
            (a[p][i], a[q][i]) = rotate(a[p][i], a[q][i]);
            (basis[p][i], basis[q][i]) = rotate(basis[p][i], basis[q][i]);
        }
        (a[p][q], a[q][p]) = (0.0, 0.0);
    }
    Err(VioError::ConvergenceFailure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MotionIntegrator, MotionSample};
    use vio_math::Vec3;

    #[test]
    fn an_interval_leaves_the_spectrum_to_the_end_of_the_call() {
        let mut prior = Matrix::<f64, 9, 9>::zeros().into_rows();
        prior[0][0] = -1.0;
        let identity = Matrix::<f64, 3, 3>::identity().into_rows();
        let zero = [[0.0; 3]; 3];
        let (next, _) = MotionCovariance(Matrix::from_rows(prior))
            .propagate_interval(
                &Matrix::zeros(),
                [identity; 2],
                [zero; 2],
                identity,
                identity,
                0.005,
                &ImuNoise::diagonal([0.0; 6]).unwrap(),
            )
            .unwrap();
        assert_eq!(next.matrix().into_rows()[0][0], -1.0);
        assert_eq!(next.clamped().unwrap().matrix().into_rows()[0][0], 0.0);
    }

    // Linear congruential generator, uniform in [-1, 1).
    fn uniform(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (*seed >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
    }

    #[test]
    fn one_call_matches_a_clamp_after_every_sample() {
        let noise = ImuNoise::diagonal([1e-4, 1e-4, 1e-4, 1e-2, 1e-2, 1e-2]).unwrap();
        let zero = Vec3::zeros();
        let mut seed = 670;
        for _ in 0..20 {
            let samples: [MotionSample<f64>; 41] = core::array::from_fn(|i| MotionSample {
                timestamp_ns: i as i64 * 5_000_000,
                angular_velocity: Vec3::from_rows([0; 3].map(|_| [2.0 * uniform(&mut seed)])),
                acceleration: Vec3::from_rows([0; 3].map(|_| [10.0 * uniform(&mut seed)])),
            });
            let mut whole = MotionIntegrator::<f64>::with_noise(zero, zero, noise).unwrap();
            let mut stepped = whole.clone();
            whole.integrate(&samples).unwrap();
            for pair in samples.windows(2) {
                stepped.integrate(pair).unwrap();
            }
            let whole = whole.covariance().matrix().into_rows();
            let stepped = stepped.covariance().matrix().into_rows();
            let largest = |m: f64, x: &f64| m.max(x.abs());
            let scale = stepped.iter().flatten().fold(0.0, largest);
            for (a, b) in whole.iter().flatten().zip(stepped.iter().flatten()) {
                assert!((a - b).abs() <= 1e-12 * scale, "{a} and {b}");
            }
        }
    }

    #[test]
    fn integration_clamps_the_spectrum_before_it_is_stored() {
        let mut rows = [[0.0; 6]; 6];
        rows[0][0] = -1.0;
        let noise = ImuNoise(Matrix::from_rows(rows));
        let zero = Vec3::zeros();
        let samples = [0, 5_000_000].map(|timestamp_ns| MotionSample {
            timestamp_ns,
            angular_velocity: zero,
            acceleration: zero,
        });
        let mut motion = MotionIntegrator::<f64>::with_noise(zero, zero, noise).unwrap();
        motion.integrate(&samples).unwrap();
        assert_eq!(motion.covariance(), MotionCovariance::zero());
    }
}
