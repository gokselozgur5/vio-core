use crate::{Matrix, Se3, VioError};

macro_rules! impl_transport_covariance {
    ($scalar:ty) => {
        impl Se3<$scalar> {
            /// Transports a twist covariance through this rigid pose.
            ///
            /// Tangents use translation-then-rotation order. If a twist maps as
            /// `xi' = Ad(T) xi`, the covariance maps as `P' = Ad(T) P Ad(T)^T`.
            /// The result is symmetrized as `(P' + P'^T) / 2`.
            ///
            /// Returns `NonFiniteInput` for a non-finite pose, covariance, or overflow.
            pub fn transport_covariance(
                &self,
                covariance: &Matrix<$scalar, 6, 6>,
            ) -> Result<Matrix<$scalar, 6, 6>, VioError> {
                let adjoint = self.adjoint()?;
                let transported = adjoint
                    .checked_mul(covariance)?
                    .checked_mul(&adjoint.transpose())?
                    .into_rows();
                let rows = core::array::from_fn(|i| {
                    core::array::from_fn(|j| 0.5 * transported[i][j] + 0.5 * transported[j][i])
                });
                if !rows.iter().flatten().all(|value| value.is_finite()) {
                    return Err(VioError::NonFiniteInput);
                }
                Ok(Matrix::from_rows(rows))
            }
        }
    };
}

impl_transport_covariance!(f32);
impl_transport_covariance!(f64);
