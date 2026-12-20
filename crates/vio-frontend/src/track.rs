//! Vectorized Lucas-Kanade patch accumulation with a scalar reference path.

use crate::patch::{PatchError, PatchSample};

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

fn finite_sample(sample: PatchSample) -> Result<PatchSample, TrackError> {
    if sample.intensity.is_finite() && sample.dx.is_finite() && sample.dy.is_finite() {
        Ok(sample)
    } else {
        Err(TrackError::NonFinite)
    }
}

fn add_sample(acc: &mut PatchNormal, reference: PatchSample, current: PatchSample) {
    let residual = reference.intensity - current.intensity;
    acc.squared_error += residual * residual;
    acc.xx += current.dx * current.dx;
    acc.xy += current.dx * current.dy;
    acc.yy += current.dy * current.dy;
    acc.bx += current.dx * residual;
    acc.by += current.dy * residual;
}

/// Accumulates Lucas-Kanade normals with a scalar loop.
pub fn accumulate_scalar(
    reference: &[PatchSample],
    current: &[PatchSample],
) -> Result<PatchNormal, TrackError> {
    if reference.len() != current.len() {
        return Err(TrackError::LengthMismatch);
    }
    let mut acc = PatchNormal {
        xx: 0.0,
        xy: 0.0,
        yy: 0.0,
        bx: 0.0,
        by: 0.0,
        squared_error: 0.0,
    };
    for (&reference, &current) in reference.iter().zip(current) {
        add_sample(&mut acc, finite_sample(reference)?, finite_sample(current)?);
    }
    Ok(acc)
}
