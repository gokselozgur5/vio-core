use vio_math::VioError;

/// A robust loss on the Euclidean norm of a whitened residual block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RobustLoss {
    Huber { scale: f64 },
}

impl RobustLoss {
    /// Returns the cost, using the convention that the quadratic cost is
    /// one half of the squared residual norm.
    pub fn cost(self, norm: f64) -> Result<f64, VioError> {
        Ok(self.evaluate(norm)?.0)
    }

    pub(crate) fn evaluate(self, norm: f64) -> Result<(f64, f64), VioError> {
        let Self::Huber { scale } = self;
        if !scale.is_finite() || !norm.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        if scale <= 0.0 || norm < 0.0 {
            return Err(VioError::InvalidParameter);
        }

        let (cost, radial_derivative) = if norm <= scale {
            ((0.5 * norm) * norm, norm)
        } else {
            (scale * (norm - 0.5 * scale), scale)
        };
        if !cost.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        Ok((cost, radial_derivative))
    }
}
