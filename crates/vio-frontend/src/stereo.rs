//! Stereo matching on rectified pyramids, where the epipolar line is the row.
//! Unrectified image pairs are not covered.

use crate::klt::{track_forward_backward, KltError};
use crate::pyramid::GrayImage;
use vio_math::VioError;

/// Acceptance limits in level-zero pixels. All bounds are inclusive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StereoMatchConfig {
    pub min_disparity: f64,
    pub max_disparity: f64,
    pub max_row_error: f64,
    pub max_return_distance: f64,
}

/// A match that passed the forward-backward, row and disparity checks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StereoMatch {
    pub right: (f64, f64),
    /// Left x minus right x.
    pub disparity: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StereoMatchError {
    InvalidInput(VioError),
    Track(KltError),
    RowMismatch,
    DisparityOutOfRange,
}

/// Tracks a left feature into the right image and applies the epipolar gate.
///
/// The search starts `predicted_disparity` pixels left of the feature. Values
/// must be finite, limits non-negative and the disparity bounds ordered.
pub fn match_stereo(
    left: &[GrayImage<'_>],
    right: &[GrayImage<'_>],
    (x, y): (f64, f64),
    predicted_disparity: f64,
    config: StereoMatchConfig,
) -> Result<StereoMatch, StereoMatchError> {
    let StereoMatchConfig {
        min_disparity,
        max_disparity,
        max_row_error,
        max_return_distance,
    } = config;
    let limits = [
        min_disparity,
        max_disparity,
        max_row_error,
        max_return_distance,
    ];
    if ![x, y, predicted_disparity]
        .iter()
        .chain(&limits)
        .all(|value| value.is_finite())
    {
        return Err(StereoMatchError::InvalidInput(VioError::NonFiniteInput));
    }
    if limits.iter().any(|&limit| limit < 0.0) || max_disparity < min_disparity {
        return Err(StereoMatchError::InvalidInput(VioError::InvalidParameter));
    }
    let estimate = (x - predicted_disparity, y);
    let (found, _) = track_forward_backward(left, right, (x, y), estimate, max_return_distance)
        .map_err(StereoMatchError::Track)?;
    if (found.1 - y).abs() > max_row_error {
        return Err(StereoMatchError::RowMismatch);
    }
    let disparity = x - found.0;
    if !(min_disparity..=max_disparity).contains(&disparity) {
        return Err(StereoMatchError::DisparityOutOfRange);
    }
    Ok(StereoMatch {
        right: found,
        disparity,
    })
}
