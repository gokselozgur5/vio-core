use crate::NormalEquations;
use vio_math::{Cholesky, Matrix, VioError};

impl<const N: usize> NormalEquations<N> {
    /// Solves the diagonally shifted system and returns the increment and
    /// predicted cost reduction in the original, undamped quadratic model.
    pub fn damped_step(&self, damping: f64) -> Result<([f64; N], f64), VioError> {
        self.validate_lm()?;
        let hessian = Matrix::from_rows(self.hessian);
        let factor = Cholesky::factor(&hessian, damping)?;
        let rhs = Matrix::from_rows(self.gradient.map(|value| [-value]));
        let solution = factor.solve(&rhs)?;
        let product = hessian.checked_mul(&solution)?;
        let delta = solution.into_rows().map(|[value]| value);
        let reduction = delta
            .iter()
            .zip(self.gradient)
            .zip(product.into_rows())
            .map(|((&step, gradient), [curvature])| -step * (gradient + 0.5 * curvature))
            .sum::<f64>();
        if !reduction.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        Ok((delta, reduction))
    }

    pub(crate) fn validate_lm(&self) -> Result<(), VioError> {
        let mut entries = self.gradient.iter().chain(self.hessian.iter().flatten());
        if !self.cost.is_finite() || !entries.all(|entry| entry.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        if self.cost < 0.0
            || Matrix::from_rows(self.hessian).transpose().into_rows() != self.hessian
        {
            return Err(VioError::InvalidParameter);
        }
        Ok(())
    }
}

use crate::{FrameHandle, KeyframeWindow, LmError, LmOptions, LmTrial};

impl<const W: usize> KeyframeWindow<W, f64> {
    pub(crate) fn evaluate_lm_step<const N: usize>(
        &mut self,
        frames: &[FrameHandle],
        equations: &mut NormalEquations<N>,
        (delta, predicted): ([f64; N], f64),
        evaluate: &mut impl FnMut(&Self) -> Result<NormalEquations<N>, LmError>,
        options: LmOptions,
        damping: f64,
    ) -> Result<LmTrial, LmError> {
        if predicted <= 0.0 {
            return Ok(options.trial(damping, Some(predicted), None));
        }
        let candidate = self.candidate(frames, &delta).map_err(LmError::Window)?;
        let next = match evaluate(&candidate) {
            Err(LmError::Numerical(VioError::InvalidProjection)) => {
                return Ok(options.trial(damping, Some(predicted), None));
            }
            result => result?,
        };
        next.validate_lm().map_err(LmError::Numerical)?;
        let actual = equations.cost - next.cost;
        let trial = options.trial(damping, Some(predicted), Some(actual));
        if trial.gain_ratio.is_some_and(|ratio| !ratio.is_finite()) {
            return Err(LmError::Numerical(VioError::NonFiniteInput));
        }
        if trial.accepted {
            *self = candidate;
            *equations = next;
        }
        Ok(trial)
    }
}
