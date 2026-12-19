use vio_math::VioError;

use crate::{
    ransac::{RansacConfig, RansacError, RansacResult, XorShift64},
    sampling::sample,
    twopoint::BearingMatch,
};

pub(super) fn search<const N: usize, M: Copy, C>(
    matches: &[BearingMatch<f64>],
    config: RansacConfig,
    rng: &mut XorShift64,
    fit: impl Fn(&[BearingMatch<f64>; N]) -> Result<C, VioError>,
    candidates: impl Fn(&C) -> &[M],
    residual: impl Fn(&M, &BearingMatch<f64>) -> Result<f64, VioError>,
) -> Result<RansacResult<M>, RansacError> {
    let is_inlier = |model: &M, pair: &BearingMatch<f64>| {
        residual(model, pair)
            .map(|value| value.abs() <= config.threshold)
            .map_err(RansacError::InvalidInput)
    };
    let mut best: Option<RansacResult<M>> = None;
    for iteration in 0..config.iterations {
        let subset = sample(rng, matches.len()).map(|index| matches[index]);
        let models = match fit(&subset) {
            Ok(models) => models,
            Err(VioError::SingularMatrix | VioError::ConvergenceFailure) => continue,
            Err(error) => return Err(RansacError::InvalidInput(error)),
        };
        for (candidate, &model) in candidates(&models).iter().enumerate() {
            let mut inlier_count = 0;
            for pair in matches {
                inlier_count += usize::from(is_inlier(&model, pair)?);
            }
            if inlier_count >= N
                && best
                    .as_ref()
                    .map_or(true, |old| inlier_count > old.inlier_count)
            {
                best = Some(RansacResult {
                    model,
                    inlier_count,
                    iteration,
                    candidate,
                });
            }
        }
    }
    best.ok_or(RansacError::NoConsensus)
}

pub(super) fn validate<const N: usize>(
    matches: &[BearingMatch<f64>],
    inliers: &[bool],
    config: RansacConfig,
) -> Result<(), RansacError> {
    if !config.threshold.is_finite() {
        return Err(RansacError::InvalidInput(VioError::NonFiniteInput));
    }
    if config.threshold <= 0.0 || config.iterations == 0 {
        return Err(RansacError::InvalidInput(VioError::InvalidParameter));
    }
    if matches.len() < N {
        return Err(RansacError::InsufficientMatches);
    }
    if inliers.len() < matches.len() {
        return Err(RansacError::InsufficientCapacity);
    }
    for pair in matches {
        crate::scoring::unit(pair.source).map_err(RansacError::InvalidInput)?;
        crate::scoring::unit(pair.destination).map_err(RansacError::InvalidInput)?;
    }
    Ok(())
}

pub(super) fn write_mask<M>(
    model: &M,
    matches: &[BearingMatch<f64>],
    inliers: &mut [bool],
    threshold: f64,
    residual: impl Fn(&M, &BearingMatch<f64>) -> Result<f64, VioError>,
) -> Result<(), RansacError> {
    for (slot, pair) in inliers.iter_mut().zip(matches) {
        *slot = residual(model, pair)
            .map_err(RansacError::InvalidInput)?
            .abs()
            <= threshold;
    }
    Ok(())
}
