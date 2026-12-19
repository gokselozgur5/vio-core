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
