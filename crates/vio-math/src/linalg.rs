use crate::{Matrix, VioError};

/// The normal matrix and gradient of a least-squares contribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalEquations<T, const N: usize> {
    /// The normal matrix, `J^T J`.
    pub hessian: Matrix<T, N, N>,
    /// The gradient, `J^T r`.
    pub gradient: Matrix<T, N, 1>,
}

macro_rules! impl_normal_equations {
    ($scalar:ty) => {
        impl<const M: usize, const N: usize> Matrix<$scalar, M, N> {
            /// Assembles `J^T J` and `J^T r` from this Jacobian and a residual
            /// defined as prediction minus observation. A subsequent solve uses
            /// the negative gradient as its right-hand side.
            ///
            /// Rank-deficient Jacobians are valid and yield a singular normal
            /// matrix in exact arithmetic. Assembly performs no regularization.
            ///
            /// Returns [`VioError::NonFiniteInput`] for non-finite operands or
            /// intermediate results, including overflow.
            pub fn normal_equations(
                &self,
                residual: &Matrix<$scalar, M, 1>,
            ) -> Result<NormalEquations<$scalar, N>, VioError> {
                let transpose = self.transpose();
                Ok(NormalEquations {
                    hessian: transpose.checked_mul(self)?,
                    gradient: transpose.checked_mul(residual)?,
                })
            }
        }
    };
}

impl_normal_equations!(f32);
impl_normal_equations!(f64);
