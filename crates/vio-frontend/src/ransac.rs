//! Deterministic robust estimation from ordered, calibrated bearing matches.

pub use crate::sampling::{XorShift64, DEFAULT_SEED};
use vio_math::VioError;

/// Bounds the search and sets the inclusive absolute residual threshold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RansacConfig {
    pub iterations: usize,
    pub threshold: f64,
}

/// Failure to estimate a model or accommodate its inlier mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RansacError {
    InvalidInput(VioError),
    InsufficientMatches,
    InsufficientCapacity,
    NoConsensus,
}

/// Highest-consensus model and its position in the deterministic search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RansacResult<M> {
    pub model: M,
    pub inlier_count: usize,
    /// Zero-based draw index, including degenerate draws.
    pub iteration: usize,
    /// Zero-based index in the minimal solver's candidate order.
    pub candidate: usize,
}

/// Estimates translation up to sign for a known source-to-destination rotation.
///
/// Scores absolute epipolar residuals on unit bearings and requires at least
/// two inliers. The first model at a given consensus size wins ties.
/// Mask entries follow input order. Extra entries are left untouched.
pub fn two_point(
    matches: &[crate::twopoint::BearingMatch<f64>],
    rotation: &vio_math::So3<f64>,
    config: RansacConfig,
    rng: &mut XorShift64,
    inliers: &mut [bool],
) -> Result<RansacResult<vio_math::Vec3<f64>>, RansacError> {
    use crate::consensus::{search, validate, write_mask};
    use crate::twopoint::BearingMatch;
    use vio_math::Vec3;

    validate::<2>(matches, inliers, config)?;
    let residual =
        |model: &Vec3<f64>, pair: &BearingMatch<f64>| pair.epipolar_residual(rotation, model);
    let result = search(
        matches,
        config,
        rng,
        |[first, second]| {
            first
                .translation_direction(second, rotation)
                .map(|model| [model])
        },
        |models| models.as_slice(),
        residual,
    )?;
    write_mask(&result.model, matches, inliers, config.threshold, residual)?;
    Ok(result)
}

/// Estimates an essential matrix for the source-to-destination pose.
///
/// Scores the absolute bilinear residual on unit bearings and requires at
/// least five inliers. Equal counts retain the earliest draw and candidate.
/// Mask entries follow input order. Extra entries are left untouched.
pub fn five_point(
    matches: &[crate::twopoint::BearingMatch<f64>],
    config: RansacConfig,
    rng: &mut XorShift64,
    inliers: &mut [bool],
) -> Result<RansacResult<vio_math::Matrix<f64, 3, 3>>, RansacError> {
    use crate::{
        consensus::{search, validate, write_mask},
        fivepoint::{essential_candidates, EssentialCandidates},
        scoring::essential_residual,
    };

    validate::<5>(matches, inliers, config)?;
    let result = search(
        matches,
        config,
        rng,
        essential_candidates,
        EssentialCandidates::as_slice,
        essential_residual,
    )?;
    write_mask(
        &result.model,
        matches,
        inliers,
        config.threshold,
        essential_residual,
    )?;
    Ok(result)
}
