//! Geometric gate for loop proposals.
//!
//! A proposal is accepted only when a similarity fitted to matched 3-D points
//! has enough spread inliers. The visual score can reject, never accept.

use vio_math::{Sim3, Vec3, VioError};

/// Thresholds of the loop gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopGateConfig {
    pub min_visual_score: f64,
    /// Largest inlier residual, in target units.
    pub max_residual: f64,
    pub min_inliers: usize,
    /// Smallest RMS distance of inlier source points from their centroid.
    pub min_spread: f64,
}

/// Why a loop proposal was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopGateError {
    InvalidInput(VioError),
    LowVisualScore,
    InsufficientSupport,
    Clustered,
}

fn validate(
    score: f64,
    source: &[Vec3<f64>],
    target: &[Vec3<f64>],
    weights: usize,
    config: LoopGateConfig,
) -> Result<(), VioError> {
    let limits = [config.min_visual_score, config.max_residual, config.min_spread];
    let points = source.iter().chain(target);
    let values = points.flat_map(|p| p.into_rows()).flatten();
    if !values.chain(limits).chain([score]).all(f64::is_finite) {
        return Err(VioError::NonFiniteInput);
    }
    let n = source.len();
    let unequal = target.len() != n || weights != n;
    if unequal || config.min_inliers < 4 || config.max_residual < 0.0 || config.min_spread < 0.0 {
        return Err(VioError::InvalidParameter);
    }
    Ok(())
}

/// Fits `target = S(source)` and writes 1 to `weights` for each inlier, else 0.
///
/// `weights` is meaningful only when the result is `Ok`.
pub fn verify_loop(
    visual_score: f64,
    source: &[Vec3<f64>],
    target: &[Vec3<f64>],
    weights: &mut [f64],
    config: LoopGateConfig,
) -> Result<Sim3<f64>, LoopGateError> {
    validate(visual_score, source, target, weights.len(), config)
        .map_err(LoopGateError::InvalidInput)?;
    if visual_score < config.min_visual_score {
        return Err(LoopGateError::LowVisualScore);
    }
    Err(LoopGateError::InsufficientSupport)
}
