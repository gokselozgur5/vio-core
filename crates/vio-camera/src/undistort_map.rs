use core::ops::{Add, Mul, Sub};

use vio_math::{Scalar, VioError};

use crate::CameraModel;

pub trait PixelCoord:
    Scalar + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
{
    fn from_index(index: usize) -> Self;
    fn floor_index(self) -> Option<usize>;
}

impl PixelCoord for f32 {
    fn from_index(index: usize) -> Self {
        index as f32
    }
    fn floor_index(self) -> Option<usize> {
        (self.is_finite() && self >= 0.0).then_some(self as usize)
    }
}

impl PixelCoord for f64 {
    fn from_index(index: usize) -> Self {
        index as f64
    }
    fn floor_index(self) -> Option<usize> {
        (self.is_finite() && self >= 0.0).then_some(self as usize)
    }
}

fn table_len(width: usize, height: usize, output_len: usize) -> Result<usize, VioError> {
    if width == 0 || height == 0 {
        return Err(VioError::InvalidParameter);
    }
    let len = width
        .checked_mul(height)
        .ok_or(VioError::InvalidParameter)?;
    if output_len < len {
        return Err(VioError::InvalidParameter);
    }
    Ok(len)
}

/// Source location of one destination pixel in a remapping table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemapSample<T: Scalar> {
    pub source: [T; 2],
    pub valid: bool,
}

impl<T: Scalar> RemapSample<T> {
    /// Marks a destination pixel whose source cannot be sampled.
    pub fn invalid() -> Self {
        Self {
            source: [T::ZERO, T::ZERO],
            valid: false,
        }
    }
}

fn inside_image<T: PixelCoord>([x, y]: [T; 2], width: usize, height: usize) -> bool {
    x >= T::ZERO && y >= T::ZERO && x <= T::from_index(width - 1) && y <= T::from_index(height - 1)
}

/// Moves a coordinate that rounding pushed past the image edge back onto it.
fn snap_to_edge<T: PixelCoord>(value: T, size: usize) -> T {
    let last = T::from_index(size - 1);
    let tolerance = T::from_index(16) * T::EPSILON * T::from_index(size);
    if value < T::ZERO && value >= T::ZERO - tolerance {
        T::ZERO
    } else if value > last && value <= last + tolerance {
        last
    } else {
        value
    }
}

/// Maps one destination pixel through unprojection and source projection.
pub(crate) fn remap_pixel<T, S, D>(
    source: &S,
    dest: &D,
    column: usize,
    row: usize,
    [source_width, source_height]: [usize; 2],
) -> RemapSample<T>
where
    T: PixelCoord,
    S: CameraModel<T>,
    D: CameraModel<T>,
{
    let pixel = [T::from_index(column), T::from_index(row)];
    let Ok(ray) = dest.unproject(&pixel) else {
        return RemapSample::invalid();
    };
    let snapped = source.project(&ray).map(|[x, y]| {
        [
            snap_to_edge(x, source_width),
            snap_to_edge(y, source_height),
        ]
    });
    match snapped {
        Ok(source)
            if source.into_iter().all(Scalar::is_finite)
                && inside_image(source, source_width, source_height) =>
        {
            RemapSample {
                source,
                valid: true,
            }
        }
        _ => RemapSample::invalid(),
    }
}

/// Fills a row-major table from destination unprojection and source projection.
///
/// `source_size` is the `[width, height]` of the image that will be sampled;
/// `width` and `height` describe the destination table.
/// A source within rounding error of the image edge is moved onto the edge.
pub fn fill_undistort_map<T, S, D>(
    source: &S,
    dest: &D,
    source_size: [usize; 2],
    width: usize,
    height: usize,
    output: &mut [RemapSample<T>],
) -> Result<(), VioError>
where
    T: PixelCoord,
    S: CameraModel<T>,
    D: CameraModel<T>,
{
    table_len(width, height, output.len())?;
    if source_size.contains(&0) {
        return Err(VioError::InvalidParameter);
    }
    for row in 0..height {
        for column in 0..width {
            output[row * width + column] = remap_pixel(source, dest, column, row, source_size);
        }
    }
    Ok(())
}

/// Row-major view of a filled remapping table.
#[derive(Debug, Clone, Copy)]
pub struct UndistortMap<'a, T: Scalar> {
    width: usize,
    height: usize,
    samples: &'a [RemapSample<T>],
}

impl<'a, T: Scalar> UndistortMap<'a, T> {
    /// Binds a filled table after checking its bounded layout.
    pub fn new(
        width: usize,
        height: usize,
        samples: &'a [RemapSample<T>],
    ) -> Result<Self, VioError> {
        table_len(width, height, samples.len())?;
        Ok(Self {
            width,
            height,
            samples,
        })
    }

    /// Returns the stored source sample for one destination pixel.
    pub fn sample_at(&self, column: usize, row: usize) -> Result<RemapSample<T>, VioError> {
        if column >= self.width || row >= self.height {
            return Err(VioError::InvalidParameter);
        }
        Ok(self.samples[row * self.width + column])
    }
}

impl<'a, T: PixelCoord> UndistortMap<'a, T> {
    /// Interpolates a source location only when all four neighbors are valid.
    ///
    /// Coordinates on or beyond the last column or row are rejected.
    pub fn interpolate(&self, [x, y]: [T; 2]) -> Result<[T; 2], VioError> {
        if !x.is_finite() || !y.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        let ix = x.floor_index().ok_or(VioError::InvalidProjection)?;
        let iy = y.floor_index().ok_or(VioError::InvalidProjection)?;
        if ix >= self.width - 1 || iy >= self.height - 1 {
            return Err(VioError::InvalidProjection);
        }
        let corners = [
            self.sample_at(ix, iy)?,
            self.sample_at(ix + 1, iy)?,
            self.sample_at(ix, iy + 1)?,
            self.sample_at(ix + 1, iy + 1)?,
        ];
        if corners.iter().any(|sample| !sample.valid) {
            return Err(VioError::InvalidProjection);
        }
        let u = x - T::from_index(ix);
        let v = y - T::from_index(iy);
        Ok(core::array::from_fn(|axis| {
            let top =
                corners[0].source[axis] + u * (corners[1].source[axis] - corners[0].source[axis]);
            let bottom =
                corners[2].source[axis] + u * (corners[3].source[axis] - corners[2].source[axis]);
            top + v * (bottom - top)
        }))
    }
}
