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
