use vio_math::VioError;

/// A robust loss on the Euclidean norm of a whitened residual block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RobustLoss {
    Huber { scale: f64 },
    Cauchy { scale: f64 },
}

impl RobustLoss {
    /// Returns the cost, using the convention that the quadratic cost is
    /// one half of the squared residual norm.
    pub fn cost(self, norm: f64) -> Result<f64, VioError> {
        Ok(self.evaluate(norm)?.0)
    }

    pub(crate) fn evaluate(self, norm: f64) -> Result<(f64, f64), VioError> {
        let (Self::Huber { scale } | Self::Cauchy { scale }) = self;
        if !scale.is_finite() || !norm.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        if scale <= 0.0 || norm < 0.0 {
            return Err(VioError::InvalidParameter);
        }

        let (cost, radial_derivative) = match self {
            Self::Huber { .. } if norm <= scale => ((0.5 * norm) * norm, norm),
            Self::Huber { .. } => (scale * (norm - 0.5 * scale), scale),
            Self::Cauchy { .. } => cauchy(norm, scale),
        };
        if !cost.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        Ok((cost, radial_derivative))
    }
}

fn cauchy(norm: f64, scale: f64) -> (f64, f64) {
    if norm <= scale {
        let ratio = norm / scale;
        let x = ratio * ratio;
        let rounded_sum = 1.0 + x;
        let correction = if rounded_sum == 1.0 {
            1.0
        } else {
            ln_positive(rounded_sum) / (rounded_sum - 1.0)
        };
        return (((0.5 * correction) * norm) * norm, norm / rounded_sum);
    }
    let inverse = scale / norm;
    let denominator = 1.0 + inverse * inverse;
    let log_ratio = if inverse >= f64::MIN_POSITIVE {
        -ln_positive(inverse)
    } else {
        ln_positive(norm) - ln_positive(scale)
    };
    let cost = (scale * (log_ratio + 0.5 * ln_positive(denominator))) * scale;
    (cost, (scale / denominator) * inverse)
}

// Reduce the mantissa to [1, 2) and evaluate the atanh series, where |z| <= 1/3.
fn ln_positive(x: f64) -> f64 {
    if x < f64::MIN_POSITIVE {
        return ln_positive(x * 4_503_599_627_370_496.0) - 52.0 * core::f64::consts::LN_2;
    }
    let bits = x.to_bits();
    let exponent = ((bits >> 52) as i32) - 1023;
    let mantissa = f64::from_bits((bits & ((1 << 52) - 1)) | 1.0_f64.to_bits());
    let z = (mantissa - 1.0) / (mantissa + 1.0);
    let mut series = 0.0;
    for k in (0..17).rev() {
        series = 1.0 / f64::from(2 * k + 1) + z * z * series;
    }
    f64::from(exponent) * core::f64::consts::LN_2 + 2.0 * z * series
}
