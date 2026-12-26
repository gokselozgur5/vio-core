use crate::{LmOptions, LmTrial};
use vio_math::VioError;

impl LmOptions {
    pub(crate) fn validate(self) -> Result<(), VioError> {
        if !self.initial_damping.is_finite() || !self.min_gain_ratio.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        if self.initial_damping <= 0.0 || !(0.0..1.0).contains(&self.min_gain_ratio) {
            return Err(VioError::InvalidParameter);
        }
        let tolerances = [self.gradient_tolerance, self.step_tolerance];
        for tolerance in tolerances.into_iter().flatten() {
            if !tolerance.is_finite() {
                return Err(VioError::NonFiniteInput);
            }
            if tolerance < 0.0 {
                return Err(VioError::InvalidParameter);
            }
        }
        Ok(())
    }

    pub(crate) fn trial(
        self,
        damping: f64,
        predicted: Option<f64>,
        actual: Option<f64>,
    ) -> LmTrial {
        let positive = predicted.filter(|&reduction| reduction > 0.0);
        let actual_reduction = positive.and(actual);
        let gain_ratio = actual_reduction.zip(positive).map(|(a, p)| a / p);
        let accepted = gain_ratio.is_some_and(|ratio| ratio > self.min_gain_ratio);
        let next_damping = if accepted {
            (damping / 3.0).max(f64::MIN_POSITIVE)
        } else {
            (damping * 10.0).min(f64::MAX)
        };
        LmTrial {
            gain_ratio,
            actual_reduction,
            predicted_reduction: predicted,
            accepted,
            damping,
            next_damping,
        }
    }
}
