use vio_math::checked_sqrt;
use vio_math::VioError::{self, NonFiniteInput};

/// One independent inverse-depth block of the normal equations (H delta = -g).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthNormalBlock<const N: usize> {
    pub diagonal: f64,
    pub gradient: f64,
    pub coupling: [f64; N],
}

impl<const N: usize> DepthNormalBlock<N> {
    pub(crate) fn validate(&self) -> Result<(), VioError> {
        let scalars = [self.diagonal, self.gradient];
        let mut entries = scalars.into_iter().chain(self.coupling);
        if !entries.all(f64::is_finite) {
            return Err(NonFiniteInput);
        }
        if self.diagonal < 0.0 {
            return Err(VioError::InvalidParameter);
        }
        if self.diagonal == 0.0
            && (self.gradient != 0.0 || self.coupling.iter().any(|&value| value != 0.0))
        {
            return Err(VioError::SingularMatrix);
        }
        Ok(())
    }

    /// Recovers the additive inverse-depth increment given a right-tangent pose increment.
    pub fn recover(&self, pose_delta: &[f64; N]) -> Result<f64, VioError> {
        self.validate()?;
        if !pose_delta.iter().all(|value| value.is_finite()) {
            return Err(NonFiniteInput);
        }
        if self.diagonal == 0.0 {
            return Ok(0.0);
        }
        let scale = checked_sqrt(self.diagonal)?;
        let mut numerator = self.gradient / scale;
        for (coupling, delta) in self.coupling.iter().zip(pose_delta) {
            numerator += (coupling / scale) * delta;
        }
        let increment = -numerator / scale;
        increment
            .is_finite()
            .then_some(increment)
            .ok_or(NonFiniteInput)
    }
}
