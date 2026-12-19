use vio_math::{Scalar, VioError};

use crate::RobustLoss;

type WeightedBlock<const M: usize, const N: usize> = (f64, [f64; M], [[f64; N]; M]);

/// Residuals and right-tangent Jacobians scaled for a robust Gauss-Newton step.
/// Returns the objective cost, weighted residual, and weighted Jacobian.
///
/// For residual norm `s`, both arrays are multiplied by `sqrt(w)`, where
/// `w = cost'(s) / s` for positive `s` and `w = 1` at zero. This gives the
/// objective gradient and the Gauss-Newton Hessian approximation.
pub fn robustify<const M: usize, const N: usize>(
    loss: RobustLoss,
    residual: &[f64; M],
    jacobian: &[[f64; N]; M],
) -> Result<WeightedBlock<M, N>, VioError> {
    if !residual
        .iter()
        .chain(jacobian.iter().flatten())
        .all(|x| x.is_finite())
    {
        return Err(VioError::NonFiniteInput);
    }
    let peak = residual
        .iter()
        .fold(f64::MIN_POSITIVE, |peak, x| peak.max(x.abs()));
    let squares = residual.iter().map(|x| (x / peak) * (x / peak)).sum();
    let norm = peak * <f64 as Scalar>::sqrt(squares);
    let cost = loss.cost(norm)?;
    let sqrt = <f64 as Scalar>::sqrt;
    let (factor, divisor) = match loss {
        RobustLoss::Huber { scale } if norm > scale => (sqrt(scale) / sqrt(norm), 1.0),
        RobustLoss::Huber { .. } => (1.0, 1.0),
        RobustLoss::Cauchy { scale } if norm > scale => {
            let ratio = scale / norm;
            (sqrt(scale) / sqrt(norm), sqrt(1.0 + ratio * ratio))
        }
        RobustLoss::Cauchy { scale } => {
            let ratio = norm / scale;
            (1.0, sqrt(1.0 + ratio * ratio))
        }
    };
    let weighted = |x| match loss {
        RobustLoss::Cauchy { .. } => ((x * factor) * factor) / divisor,
        RobustLoss::Huber { .. } => x * factor,
    };
    let residual = residual.map(weighted);
    let jacobian = jacobian.map(|row| row.map(weighted));
    Ok((cost, residual, jacobian))
}
