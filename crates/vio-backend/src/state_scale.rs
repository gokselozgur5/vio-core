use crate::NormalEquations;
use vio_math::{Cholesky, Matrix, VioError};

impl<const N: usize> NormalEquations<N> {
    /// Solves `H delta = -g` in scaled units and returns `delta` unscaled.
    ///
    /// With `S = diag(scale)`, this factors `(S H S) y = -S g` and returns
    /// `S y`. No damping is added. `scale[i]` is the size of one scaled unit
    /// of coordinate `i`.
    ///
    /// A non-finite scale or arithmetic returns `NonFiniteInput`, a zero or
    /// negative scale returns `InvalidParameter`, and a scaled system that is
    /// not positive definite returns `SingularMatrix`. A scale that takes a
    /// positive diagonal entry of `H` below `f64::MIN_POSITIVE` also returns
    /// `InvalidParameter`.
    pub fn scaled_step(&self, scale: &[f64; N]) -> Result<[f64; N], VioError> {
        self.validate_lm()?;
        if !scale.iter().all(|value| value.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        if scale.iter().any(|&value| value <= 0.0) {
            return Err(VioError::InvalidParameter);
        }
        // Taking the factors in index order keeps both triangles bit-identical.
        let scaled: [[f64; N]; N] = core::array::from_fn(|i| {
            core::array::from_fn(|j| self.hessian[i][j] * scale[i.min(j)] * scale[i.max(j)])
        });
        // A subnormal diagonal has lost the precision the factorization needs.
        if (0..N).any(|i| self.hessian[i][i] > 0.0 && scaled[i][i] < f64::MIN_POSITIVE) {
            return Err(VioError::InvalidParameter);
        }
        let hessian = Matrix::<f64, N, N>::from_rows(scaled);
        let rhs: [[f64; 1]; N] = core::array::from_fn(|i| [-self.gradient[i] * scale[i]]);
        let solution = Cholesky::factor(&hessian, 0.0)?
            .solve(&Matrix::from_rows(rhs))?
            .into_rows();
        let step: [f64; N] = core::array::from_fn(|i| solution[i][0] * scale[i]);
        if step.iter().all(|value| value.is_finite()) {
            Ok(step)
        } else {
            Err(VioError::NonFiniteInput)
        }
    }
}
