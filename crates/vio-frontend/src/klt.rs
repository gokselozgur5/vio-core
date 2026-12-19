use crate::patch::{sample_bilinear, sample_patch, PatchError, PatchSample};
use crate::pyramid::GrayImage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KltError {
    InvalidPyramid,
    Sampling(PatchError),
    IllConditioned,
    Diverged,
}

const RADIUS: usize = 4;
const SIDE: usize = 2 * RADIUS + 1;
const AREA: usize = SIDE * SIDE;

fn track_level(
    reference: GrayImage<'_>,
    target: GrayImage<'_>,
    (x, y): (f64, f64),
    (mut u, mut v): (f64, f64),
) -> Result<(f64, f64), KltError> {
    let radius = RADIUS as f64;
    let mut template = [PatchSample {
        intensity: 0.0,
        dx: 0.0,
        dy: 0.0,
    }; AREA];
    sample_patch(
        reference,
        (x - radius, y - radius),
        (SIDE, SIDE),
        &mut template,
    )
    .map_err(KltError::Sampling)?;

    for _ in 0..24 {
        let (mut xx, mut xy, mut yy, mut bx, mut by) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (index, a) in template.iter().enumerate() {
            let i = (index % SIDE) as f64 - radius;
            let j = (index / SIDE) as f64 - radius;
            let b = sample_bilinear(target, (u + i, v + j)).map_err(KltError::Sampling)?;
            let residual = a.intensity - b.intensity;
            xx += b.dx * b.dx;
            xy += b.dx * b.dy;
            yy += b.dy * b.dy;
            bx += b.dx * residual;
            by += b.dy * residual;
        }
        let trace = xx + yy;
        let det = xx * yy - xy * xy;
        if det <= trace * (0.01 * trace).max(81.0) {
            return Err(KltError::IllConditioned);
        }
        let du = (yy * bx - xy * by) / det;
        let dv = (xx * by - xy * bx) / det;
        let step = du * du + dv * dv;
        if step <= 0.000001 {
            return Ok((u, v));
        }
        u += du;
        v += dv;
    }
    Err(KltError::Diverged)
}

/// Tracks a feature through paired octaves using a 9 by 9 window per level.
///
/// Supply both pyramids finest first, with the dimensions and centered
/// decimation used by [`crate::pyramid::build_pyramid`]. Positions and the
/// returned target position are in level-zero pixels, with x right and y down.
/// Every sample in both windows requires full bilinear support.
pub fn track(
    reference: &[GrayImage<'_>],
    target: &[GrayImage<'_>],
    (x, y): (f64, f64),
    (u, v): (f64, f64),
) -> Result<(f64, f64), KltError> {
    let levels = reference.len();
    if levels == 0 || levels != target.len() || levels > usize::BITS as usize {
        return Err(KltError::InvalidPyramid);
    }
    let mut size = reference[0].size();
    for (reference, target) in reference.iter().zip(target) {
        if reference.size() != size || target.size() != size {
            return Err(KltError::InvalidPyramid);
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
        )?;
        if level > 0 {
            estimate = (2.0 * estimate.0, 2.0 * estimate.1);
        }
    }
    Ok(estimate)
}
