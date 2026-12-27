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

/// Fits `target = S(source)` and writes 1 to `weights` for each inlier, else 0.
///
/// `weights` is meaningful only when the result is `Ok`.
pub fn verify_loop(
    _visual_score: f64,
    _source: &[Vec3<f64>],
    _target: &[Vec3<f64>],
    _weights: &mut [f64],
    _config: LoopGateConfig,
) -> Result<Sim3<f64>, LoopGateError> {
    Err(LoopGateError::InsufficientSupport)
}
