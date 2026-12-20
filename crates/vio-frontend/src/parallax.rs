//! Keyframe selection from inlier ray parallax and track health.

use vio_math::{checked_atan2, So3, Vec3, VioError};

use crate::scoring::unit;
use crate::twopoint::BearingMatch;

fn as_vec(ray: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(ray.map(|value| [value]))
}

fn length(ray: [f64; 3]) -> f64 {
    (ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]).sqrt()
}

/// Returns the angle in radians between `rotation * source` and `destination`.
pub fn ray_parallax(pair: &BearingMatch<f64>, rotation: &So3<f64>) -> Result<f64, KeyframeError> {
    let source = unit(pair.source).map_err(KeyframeError::InvalidInput)?;
    let rotated = rotation
        .act(&as_vec(source))
        .map_err(KeyframeError::InvalidInput)?;
    let aligned = unit(rotated).map_err(KeyframeError::InvalidInput)?;
    let destination = unit(pair.destination).map_err(KeyframeError::InvalidInput)?;
    let sine = length(
        as_vec(aligned)
            .cross(&as_vec(destination))
            .map_err(KeyframeError::InvalidInput)?
            .into_rows()
            .map(|[value]| value),
    );
    let cosine =
        aligned[0] * destination[0] + aligned[1] * destination[1] + aligned[2] * destination[2];
    checked_atan2(sine, cosine).map_err(KeyframeError::InvalidInput)
}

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
