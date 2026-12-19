//! Bilinear sampling of strided grayscale images.

use crate::pyramid::GrayImage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchError {
    NonFiniteOrigin,
    IncompleteSupport,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchSample {
    pub intensity: f64,
    pub dx: f64,
    pub dy: f64,
}

/// Samples intensity and its spatial derivatives in units per pixel.
///
/// Integer coordinates are pixel centers, with x rightward and y downward.
/// At integer coordinates the cell to the right and below defines the
/// derivatives. All four pixels must be present even if a weight is zero.
pub fn sample_bilinear(
    image: GrayImage<'_>,
    (x, y): (f64, f64),
) -> Result<PatchSample, PatchError> {
    if !x.is_finite() || !y.is_finite() {
        return Err(PatchError::NonFiniteOrigin);
    }
    let (ix, iy) = (x as usize, y as usize);
    let (width, height) = image.size();
    if x < 0.0 || y < 0.0 || ix >= width - 1 || iy >= height - 1 {
        return Err(PatchError::IncompleteSupport);
    }
    Ok(interpolate(image, (ix, iy), (x - ix as f64, y - iy as f64)))
}

fn interpolate(image: GrayImage<'_>, (x, y): (usize, usize), (u, v): (f64, f64)) -> PatchSample {
    let top = image.row(y).unwrap();
    let bottom = image.row(y + 1).unwrap();
    let (a, b) = (f64::from(top[x]), f64::from(top[x + 1]));
    let (c, d) = (f64::from(bottom[x]), f64::from(bottom[x + 1]));
    PatchSample {
        intensity: (1.0 - v) * (a + u * (b - a)) + v * (c + u * (d - c)),
        dx: (1.0 - v) * (b - a) + v * (d - c),
        dy: (1.0 - u) * (c - a) + u * (d - b),
    }
}
