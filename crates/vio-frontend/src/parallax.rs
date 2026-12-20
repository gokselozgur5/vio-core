//! Keyframe selection from inlier ray parallax and track health.

use vio_math::VioError;

/// Inclusive inlier-count and median-parallax gates for a candidate frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyframeConfig {
    pub min_inliers: usize,
    pub min_parallax_rad: f64,
}

/// Failure to score correspondences or apply the selection gates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyframeError {
    InvalidInput(VioError),
    EmptyCorrespondences,
    InsufficientCapacity,
}

/// Median inlier parallax, healthy-track count, and the selection bit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyframeDecision {
    pub select: bool,
    pub median_parallax_rad: f64,
    pub inlier_count: usize,
}
