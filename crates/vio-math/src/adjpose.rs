use crate::{Matrix, Se3, VioError};

macro_rules! impl_adjoint {
    ($scalar:ty) => {
        impl Se3<$scalar> {
            /// Returns the adjoint for tangents ordered as translation then rotation.
            ///
            /// For a tangent `xi`, `T * Exp(xi) * T^-1 = Exp(Ad(T) * xi)`.
            /// This maps a right perturbation of `T` to its equivalent left perturbation.
            ///
            /// Returns `NonFiniteInput` for non-finite values or overflow.
            pub fn adjoint(&self) -> Result<Matrix<$scalar, 6, 6>, VioError> {
                let rotation = self.rot.matrix();
                let coupling = self.trans.skew()?.checked_mul(&rotation)?.into_rows();
                let rotation = rotation.into_rows();

                let mut rows = [[0.0; 6]; 6];
                for i in 0..3 {
                    rows[i][..3].copy_from_slice(&rotation[i]);
                    rows[i][3..].copy_from_slice(&coupling[i]);
                    rows[i + 3][3..].copy_from_slice(&rotation[i]);
                }
                Ok(Matrix::from_rows(rows))
            }
        }
    };
}

impl_adjoint!(f32);
impl_adjoint!(f64);
