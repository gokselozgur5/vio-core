use crate::NormalEquations;
use vio_math::{Cholesky, Matrix, VioError};

/// Refuses a non-finite scale first, then a zero or negative one.
pub(crate) fn validate_scale(scale: &[f64]) -> Result<(), VioError> {
    if !scale.iter().all(|value| value.is_finite()) {
        return Err(VioError::NonFiniteInput);
    }
    if scale.iter().any(|&value| value <= 0.0) {
        return Err(VioError::InvalidParameter);
    }
    Ok(())
}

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
        self.solve_scaled(scale, 0.0)
    }

    /// Solves `(S H S + damping * I) y = -S g` and returns `S y` with the
    /// predicted cost reduction in the original, undamped quadratic model.
    ///
    /// The scale follows [`Self::scaled_step`] and `damping` follows
    /// [`Self::damped_step`]. With damping, a subnormal scaled diagonal is
    /// refused only when the scale made the entry smaller. A non-finite
    /// reduction returns `NonFiniteInput`.
    pub fn scaled_damped_step(
        &self,
        scale: &[f64; N],
        damping: f64,
    ) -> Result<([f64; N], f64), VioError> {
        let step = self.solve_scaled(scale, damping)?;
        let column = Matrix::from_rows(step.map(|value| [value]));
        let product = Matrix::from_rows(self.hessian).checked_mul(&column)?;
        let reduction = step
            .iter()
            .zip(self.gradient)
            .zip(product.into_rows())
            .map(|((&step, gradient), [curvature])| -step * (gradient + 0.5 * curvature))
            .sum::<f64>();
        if !reduction.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        Ok((step, reduction))
    }

    fn solve_scaled(&self, scale: &[f64; N], damping: f64) -> Result<[f64; N], VioError> {
        self.validate_lm()?;
        validate_scale(scale)?;
        // Taking the factors in index order keeps both triangles bit-identical.
        let scaled: [[f64; N]; N] = core::array::from_fn(|i| {
            core::array::from_fn(|j| self.hessian[i][j] * scale[i.min(j)] * scale[i.max(j)])
        });
        // A subnormal diagonal has lost the precision the factorization needs.
        // Damping dominates a diagonal that was already this small before scaling.
        if (0..N).any(|i| {
            let (original, entry) = (self.hessian[i][i], scaled[i][i]);
            original > 0.0 && entry < f64::MIN_POSITIVE && (damping == 0.0 || entry < original)
        }) {
            return Err(VioError::InvalidParameter);
        }
        let hessian = Matrix::<f64, N, N>::from_rows(scaled);
        let rhs: [[f64; 1]; N] = core::array::from_fn(|i| [-self.gradient[i] * scale[i]]);
        let solution = Cholesky::factor(&hessian, damping)?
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
