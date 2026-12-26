//! Vectorized Lucas-Kanade patch accumulation with a scalar reference path.

use crate::patch::{sample_bilinear, sample_patch, PatchError, PatchSample};
use crate::pyramid::GrayImage;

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

const LANES: usize = 4;
const RADIUS: usize = 4;
const SIDE: usize = 2 * RADIUS + 1;
const AREA: usize = SIDE * SIDE;

fn conditioned_determinant(xx: f64, xy: f64, yy: f64) -> Result<f64, TrackError> {
    let trace = xx + yy;
    let det = xx * yy - xy * xy;
    if det <= trace * (0.01 * trace).max(AREA as f64) {
        return Err(TrackError::IllConditioned);
    }
    Ok(det)
}

/// Accumulates Lucas-Kanade normals in four-wide lanes with a scalar tail.
pub fn accumulate(
    reference: &[PatchSample],
    current: &[PatchSample],
) -> Result<PatchNormal, TrackError> {
    if reference.len() != current.len() {
        return Err(TrackError::LengthMismatch);
    }
    if reference.len() < LANES {
        return accumulate_scalar(reference, current);
    }
    let mut acc = PatchNormal {
        xx: 0.0,
        xy: 0.0,
        yy: 0.0,
        bx: 0.0,
        by: 0.0,
        squared_error: 0.0,
    };
    let mut index = 0;
    while index + LANES <= reference.len() {
        let mut residual = [0.0; LANES];
        let mut dx = [0.0; LANES];
        let mut dy = [0.0; LANES];
        for lane in 0..LANES {
            let a = finite_sample(reference[index + lane])?;
            let b = finite_sample(current[index + lane])?;
            residual[lane] = a.intensity - b.intensity;
            dx[lane] = b.dx;
            dy[lane] = b.dy;
        }
        for lane in 0..LANES {
            acc.squared_error += residual[lane] * residual[lane];
            acc.xx += dx[lane] * dx[lane];
            acc.xy += dx[lane] * dy[lane];
            acc.yy += dy[lane] * dy[lane];
            acc.bx += dx[lane] * residual[lane];
            acc.by += dy[lane] * residual[lane];
        }
        index += LANES;
    }
    if index < reference.len() {
        let tail = accumulate_scalar(&reference[index..], &current[index..])?;
        acc.xx += tail.xx;
        acc.xy += tail.xy;
        acc.yy += tail.yy;
        acc.bx += tail.bx;
        acc.by += tail.by;
        acc.squared_error += tail.squared_error;
    }
    Ok(acc)
}

fn sample_template(
    reference: GrayImage<'_>,
    (x, y): (f64, f64),
) -> Result<[PatchSample; AREA], TrackError> {
    let radius = RADIUS as f64;
    let blank = PatchSample {
        intensity: 0.0,
        dx: 0.0,
        dy: 0.0,
    };
    let mut template = [blank; AREA];
    sample_patch(
        reference,
        (x - radius, y - radius),
        (SIDE, SIDE),
        &mut template,
    )
    .map_err(TrackError::Sampling)?;
    let start = accumulate(&template, &template)?;
    conditioned_determinant(start.xx, start.xy, start.yy)?;
    Ok(template)
}

fn track_level(
    reference: GrayImage<'_>,
    target: GrayImage<'_>,
    origin: (f64, f64),
    (mut u, mut v): (f64, f64),
    max_alternation: f64,
) -> Result<(f64, f64), TrackError> {
    let radius = RADIUS as f64;
    let template = sample_template(reference, origin)?;
    let blank = PatchSample {
        intensity: 0.0,
        dx: 0.0,
        dy: 0.0,
    };
    let mut current = [blank; AREA];
    let mut previous = (0.0, 0.0);
    for _ in 0..24 {
        for (index, sample) in current.iter_mut().enumerate() {
            let i = (index % SIDE) as f64 - radius;
            let j = (index / SIDE) as f64 - radius;
            *sample = sample_bilinear(target, (u + i, v + j)).map_err(TrackError::Sampling)?;
        }
        let normal = accumulate(&template, &current)?;
        let det = conditioned_determinant(normal.xx, normal.xy, normal.yy)?;
        let du = (normal.yy * normal.bx - normal.xy * normal.by) / det;
        let dv = (normal.xx * normal.by - normal.xy * normal.bx) / det;
        let step = du * du + dv * dv;
        if !step.is_finite() || step > 16.0 {
            return Err(TrackError::Diverged);
        }
        // The gradients jump at pixel centers, so steps can alternate around one.
        let (su, sv) = (du + previous.0, dv + previous.1);
        let alternates = step <= max_alternation * max_alternation && su * su + sv * sv <= 1e-6;
        if step <= 1e-6 || alternates {
            if normal.squared_error > AREA as f64 * 400.0 {
                return Err(TrackError::Diverged);
            }
            return Ok(if alternates {
                (u + 0.5 * du, v + 0.5 * dv)
            } else {
                (u, v)
            });
        }
        previous = (du, dv);
        u += du;
        v += dv;
    }
    Err(TrackError::Diverged)
}

/// Tracks a feature through paired octaves using vector patch accumulation.
///
/// The pyramid layout, window, step limits and right-update convention match
/// [`crate::klt::track`]. Accumulation uses four-wide lanes with a scalar tail.
pub fn track(
    reference: &[GrayImage<'_>],
    target: &[GrayImage<'_>],
    (x, y): (f64, f64),
    (u, v): (f64, f64),
) -> Result<(f64, f64), TrackError> {
    let levels = reference.len();
    if levels == 0 || levels != target.len() || levels > usize::BITS as usize {
        return Err(TrackError::InvalidPyramid);
    }
    let mut size = reference[0].size();
    for (level, (reference, target)) in reference.iter().zip(target).enumerate() {
        if reference.size() != size || target.size() != size {
            return Err(TrackError::InvalidPyramid);
        }
        if size == (1, 1) && level + 1 < levels {
            return Err(TrackError::InvalidPyramid);
        }
        size = (size.0.div_ceil(2), size.1.div_ceil(2));
    }

    let scale = (1usize << (levels - 1)) as f64;
    let mut estimate = (u / scale, v / scale);
    for level in (0..levels).rev() {
        let scale = (1usize << level) as f64;
        estimate = track_level(
            reference[level],
            target[level],
            (x / scale, y / scale),
            estimate,
            if level == 0 { 0.1 } else { 0.25 },
        )?;
        if level > 0 {
            estimate = (2.0 * estimate.0, 2.0 * estimate.1);
        }
    }
    Ok(estimate)
}
