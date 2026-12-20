//! Keyframe selection from inlier ray parallax and track health.

use vio_math::{checked_atan2, Scalar, So3, Vec3, VioError};

use crate::scoring::unit;
use crate::twopoint::BearingMatch;

fn as_vec(ray: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(ray.map(|value| [value]))
}

fn length(ray: [f64; 3]) -> f64 {
    Scalar::sqrt(ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2])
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

fn sort_ascending(values: &mut [f64]) {
    for i in 1..values.len() {
        let mut j = i;
        while j > 0 && values[j] < values[j - 1] {
            values.swap(j, j - 1);
            j -= 1;
        }
    }
}

/// Writes inlier parallax into `scratch` and returns the median angle.
///
/// An even count averages the two central samples after a stable insertion sort.
pub fn median_inlier_parallax(
    matches: &[BearingMatch<f64>],
    inliers: &[bool],
    rotation: &So3<f64>,
    scratch: &mut [f64],
) -> Result<(f64, usize), KeyframeError> {
    if matches.is_empty() {
        return Err(KeyframeError::EmptyCorrespondences);
    }
    if inliers.len() < matches.len() {
        return Err(KeyframeError::InsufficientCapacity);
    }
    let mut count = 0;
    for (pair, &keep) in matches.iter().zip(inliers) {
        if keep {
            if count == scratch.len() {
                return Err(KeyframeError::InsufficientCapacity);
            }
            scratch[count] = ray_parallax(pair, rotation)?;
            count += 1;
        }
    }
    if count == 0 {
        return Err(KeyframeError::EmptyCorrespondences);
    }
    sort_ascending(&mut scratch[..count]);
    let mid = count / 2;
    let median = if count % 2 == 1 {
        scratch[mid]
    } else {
        0.5 * (scratch[mid - 1] + scratch[mid])
    };
    Ok((median, count))
}

fn validate_config(config: KeyframeConfig) -> Result<(), KeyframeError> {
    if !config.min_parallax_rad.is_finite() {
        return Err(KeyframeError::InvalidInput(VioError::NonFiniteInput));
    }
    if config.min_inliers == 0 || config.min_parallax_rad <= 0.0 {
        return Err(KeyframeError::InvalidInput(VioError::InvalidParameter));
    }
    Ok(())
}

/// Selects a keyframe when track health and median parallax both meet the gates.
///
/// Equality with either threshold selects the frame. Pure rotation stays below
/// the documented 0.5 degree median-parallax floor when correspondences agree.
pub fn select_keyframe(
    matches: &[BearingMatch<f64>],
    inliers: &[bool],
    rotation: &So3<f64>,
    config: KeyframeConfig,
    scratch: &mut [f64],
) -> Result<KeyframeDecision, KeyframeError> {
    validate_config(config)?;
    let (median_parallax_rad, inlier_count) =
        median_inlier_parallax(matches, inliers, rotation, scratch)?;
    Ok(KeyframeDecision {
        select: inlier_count >= config.min_inliers
            && median_parallax_rad >= config.min_parallax_rad,
        median_parallax_rad,
        inlier_count,
    })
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
