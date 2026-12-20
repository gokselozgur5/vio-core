//! Vectorized Lucas-Kanade patch accumulation with a scalar reference path.

use crate::patch::PatchError;

/// Failure while accumulating a patch or refining a track.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackError {
    InvalidPyramid,
    Sampling(PatchError),
    IllConditioned,
    Diverged,
    NonFinite,
    LengthMismatch,
}

/// Lucas-Kanade normal equations and photometric residual for one patch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchNormal {
    pub xx: f64,
    pub xy: f64,
    pub yy: f64,
    pub bx: f64,
    pub by: f64,
    pub squared_error: f64,
}
