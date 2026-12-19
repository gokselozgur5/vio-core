use crate::patch::{sample_bilinear, PatchError};
use crate::pyramid::GrayImage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KltError {
    Sampling(PatchError),
    IllConditioned,
    Diverged,
}

/// Refines a target position at one resolution using a 9 by 9 pixel window.
/// Positions are pixel centers in the respective images.
pub fn track_level(
    reference: GrayImage<'_>,
    target: GrayImage<'_>,
    (x, y): (f64, f64),
    (mut u, mut v): (f64, f64),
) -> Result<(f64, f64), KltError> {
    for _ in 0..24 {
        let (mut xx, mut xy, mut yy, mut bx, mut by) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for j in -4..=4 {
            for i in -4..=4 {
                let (i, j) = (f64::from(i), f64::from(j));
                let a = sample_bilinear(reference, (x + i, y + j)).map_err(KltError::Sampling)?;
                let b = sample_bilinear(target, (u + i, v + j)).map_err(KltError::Sampling)?;
                let residual = a.intensity - b.intensity;
                xx += b.dx * b.dx;
                xy += b.dx * b.dy;
                yy += b.dy * b.dy;
                bx += b.dx * residual;
                by += b.dy * residual;
            }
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
