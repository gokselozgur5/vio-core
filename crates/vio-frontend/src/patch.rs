//! Bilinear sampling of strided grayscale images.

use crate::pyramid::GrayImage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchError {
    NonFiniteOrigin,
    InvalidDimensions,
    SizeOverflow,
    OutputTooShort,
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
/// The derivatives are the bilinear blend, with the weights of the intensity,
/// of the central differences at the four pixels of the cell. A neighbor
/// beyond the image is the one reflected about the edge pixel, so the
/// derivative across an edge is zero there. All four pixels of the cell must
/// be present even if a weight is zero.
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

/// Samples intensity alone, with the support rule of [`sample_bilinear`].
pub fn sample_intensity(image: GrayImage<'_>, (x, y): (f64, f64)) -> Result<f64, PatchError> {
    if !x.is_finite() || !y.is_finite() {
        return Err(PatchError::NonFiniteOrigin);
    }
    let (ix, iy) = (x as usize, y as usize);
    let (width, height) = image.size();
    if x < 0.0 || y < 0.0 || ix >= width - 1 || iy >= height - 1 {
        return Err(PatchError::IncompleteSupport);
    }
    let (u, v) = (x - ix as f64, y - iy as f64);
    let (top, bottom) = (image.row(iy).unwrap(), image.row(iy + 1).unwrap());
    let (a, b) = (f64::from(top[ix]), f64::from(top[ix + 1]));
    let (c, d) = (f64::from(bottom[ix]), f64::from(bottom[ix + 1]));
    Ok((1.0 - v) * (a + u * (b - a)) + v * (c + u * (d - c)))
}

/// Index of a pixel after reflection about the edge pixels, at any distance.
fn reflect(i: isize, n: usize) -> usize {
    let period = 2 * (n as isize - 1).max(1);
    let m = i.rem_euclid(period);
    ((if m >= n as isize { period - m } else { m }) as usize).min(n - 1)
}

/// The four corners of a bilinear cell, each as its pixel after reflection and
/// whether it lies in the image, then the fractional offsets.
type Cell = ([((usize, usize), bool); 4], (f64, f64));

fn reflected_cell(image: GrayImage<'_>, (x, y): (f64, f64)) -> Result<Cell, PatchError> {
    if !x.is_finite() || !y.is_finite() {
        return Err(PatchError::NonFiniteOrigin);
    }
    if x.abs() > 1e9 || y.abs() > 1e9 {
        return Err(PatchError::IncompleteSupport);
    }
    let floor = |value: f64| value as isize - isize::from(value < (value as isize) as f64);
    let (ix, iy) = (floor(x), floor(y));
    let (width, height) = image.size();
    let corner = |dx: isize, dy: isize| {
        let (cx, cy) = (ix + dx, iy + dy);
        let inside = cx >= 0 && cy >= 0 && (cx as usize) < width && (cy as usize) < height;
        ((reflect(cx, width), reflect(cy, height)), inside)
    };
    let corners = [corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1)];
    Ok((corners, (x - ix as f64, y - iy as f64)))
}

/// Samples intensity on or beyond the image border.
///
/// A pixel beyond the image reads the one reflected about the edge pixel. A
/// coordinate larger than 1e9 in magnitude is [`PatchError::IncompleteSupport`].
pub fn sample_reflected_intensity(image: GrayImage<'_>, at: (f64, f64)) -> Result<f64, PatchError> {
    let (corners, (u, v)) = reflected_cell(image, at)?;
    let [a, b, c, d] = corners.map(|((x, y), _)| f64::from(image.row(y).unwrap()[x]));
    Ok((1.0 - v) * (a + u * (b - a)) + v * (c + u * (d - c)))
}

/// Like [`sample_bilinear`] for a position on or beyond the image border.
///
/// The intensity is that of [`sample_reflected_intensity`]. A pixel beyond the
/// image contributes a zero derivative.
pub fn sample_reflected(image: GrayImage<'_>, at: (f64, f64)) -> Result<PatchSample, PatchError> {
    let (corners, (u, v)) = reflected_cell(image, at)?;
    let blend = |[a, b, c, d]: [f64; 4]| (1.0 - v) * (a + u * (b - a)) + v * (c + u * (d - c));
    let slopes = corners.map(|(at, inside)| match inside {
        true => central(image, at),
        false => (0.0, 0.0),
    });
    Ok(PatchSample {
        intensity: blend(corners.map(|((x, y), _)| f64::from(image.row(y).unwrap()[x]))),
        dx: blend(slopes.map(|slope| slope.0)),
        dy: blend(slopes.map(|slope| slope.1)),
    })
}

fn interpolate(image: GrayImage<'_>, (x, y): (usize, usize), (u, v): (f64, f64)) -> PatchSample {
    let top = image.row(y).unwrap();
    let bottom = image.row(y + 1).unwrap();
    let (a, b) = (f64::from(top[x]), f64::from(top[x + 1]));
    let (c, d) = (f64::from(bottom[x]), f64::from(bottom[x + 1]));
    let blend = |[a, b, c, d]: [f64; 4]| (1.0 - v) * (a + u * (b - a)) + v * (c + u * (d - c));
    let slopes = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)].map(|at| central(image, at));
    PatchSample {
        intensity: blend([a, b, c, d]),
        dx: blend(slopes.map(|slope| slope.0)),
        dy: blend(slopes.map(|slope| slope.1)),
    }
}

/// Half the difference of the two neighbors of a pixel along each axis.
/// A neighbor beyond the image is the one reflected about the edge pixel.
fn central(image: GrayImage<'_>, (x, y): (usize, usize)) -> (f64, f64) {
    let (width, height) = image.size();
    let at = |x: usize, y: usize| f64::from(image.row(y).unwrap()[x]);
    let near = |i: usize, n: usize| {
        (
            if i == 0 { 1.min(n - 1) } else { i - 1 },
            if i + 1 == n {
                i.saturating_sub(1)
            } else {
                i + 1
            },
        )
    };
    let ((left, right), (up, down)) = (near(x, width), near(y, height));
    (
        0.5 * (at(right, y) - at(left, y)),
        0.5 * (at(x, down) - at(x, up)),
    )
}

/// Samples a rectangular patch into row-major caller-provided storage.
///
/// The origin is the first sample's pixel-center coordinate. Adjacent samples
/// are one pixel apart and share the origin's fractional offsets. The same
/// cell and derivative convention as [`sample_bilinear`] applies throughout.
/// Errors leave the entire output untouched. Extra output entries are untouched.
pub fn sample_patch(
    image: GrayImage<'_>,
    (x, y): (f64, f64),
    (width, height): (usize, usize),
    output: &mut [PatchSample],
) -> Result<(), PatchError> {
    if !x.is_finite() || !y.is_finite() {
        return Err(PatchError::NonFiniteOrigin);
    }
    if width == 0 || height == 0 {
        return Err(PatchError::InvalidDimensions);
    }
    let len = width.checked_mul(height).ok_or(PatchError::SizeOverflow)?;
    let (ix, iy) = (x as usize, y as usize);
    let (image_width, image_height) = image.size();
    if x < 0.0
        || y < 0.0
        || width >= image_width.saturating_sub(ix)
        || height >= image_height.saturating_sub(iy)
    {
        return Err(PatchError::IncompleteSupport);
    }
    let output = output.get_mut(..len).ok_or(PatchError::OutputTooShort)?;
    let fraction = (x - ix as f64, y - iy as f64);
    for (dy, row) in output.chunks_exact_mut(width).enumerate() {
        for (dx, sample) in row.iter_mut().enumerate() {
            *sample = interpolate(image, (ix + dx, iy + dy), fraction);
        }
    }
    Ok(())
}
