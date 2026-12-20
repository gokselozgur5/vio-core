use vio_math::{Scalar, VioError};

use crate::CameraModel;

trait PixelCoord: Scalar {
    fn from_index(index: usize) -> Self;
}

impl PixelCoord for f32 {
    fn from_index(index: usize) -> Self {
        index as f32
    }
}

impl PixelCoord for f64 {
    fn from_index(index: usize) -> Self {
        index as f64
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

/// Maps one destination pixel through unprojection and source projection.
pub fn remap_pixel<T, S, D>(
    source: &S,
    dest: &D,
    column: usize,
    row: usize,
    width: usize,
    height: usize,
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
    match source.project(&ray) {
        Ok(source)
            if source.into_iter().all(Scalar::is_finite) && inside_image(source, width, height) =>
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
pub fn fill_undistort_map<T, S, D>(
    source: &S,
    dest: &D,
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
    for row in 0..height {
        for column in 0..width {
            output[row * width + column] = remap_pixel(source, dest, column, row, width, height);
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
