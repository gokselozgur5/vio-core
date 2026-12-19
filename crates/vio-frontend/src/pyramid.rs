#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyramidError {
    InvalidDimensions,
    InvalidStride,
    SizeOverflow,
    InputTooShort,
    OutputTooShort,
    InvalidLevelCount,
}

/// A borrowed grayscale image with a row stride measured in bytes.
#[derive(Debug, Clone, Copy)]
pub struct GrayImage<'a> {
    pixels: &'a [u8],
    width: usize,
    height: usize,
    stride: usize,
}

impl<'a> GrayImage<'a> {
    /// Size is (width, height). The final row may omit padding.
    pub fn new(
        pixels: &'a [u8],
        size: (usize, usize),
        stride: usize,
    ) -> Result<Self, PyramidError> {
        let (width, height) = size;
        if width == 0 || height == 0 {
            return Err(PyramidError::InvalidDimensions);
        }
        if stride < width {
            return Err(PyramidError::InvalidStride);
        }
        let len = (height - 1)
            .checked_mul(stride)
            .and_then(|offset| offset.checked_add(width))
            .ok_or(PyramidError::SizeOverflow)?;
        let pixels = pixels.get(..len).ok_or(PyramidError::InputTooShort)?;
        Ok(Self {
            pixels,
            width,
            height,
            stride,
        })
    }

    pub fn row(&self, y: usize) -> Option<&'a [u8]> {
        (y < self.height).then(|| &self.pixels[y * self.stride..][..self.width])
    }
}

fn half_size((width, height): (usize, usize)) -> (usize, usize) {
    (width.div_ceil(2), height.div_ceil(2))
}

impl GrayImage<'_> {
    /// Returns the visible image dimensions as (width, height).
    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Writes a tightly packed octave with dimensions rounded up after halving.
    ///
    /// Samples are centered at (2x, 2y). The separable [1, 2, 1] kernel
    /// clamps coordinates to the image edge and rounds the final sum to the
    /// nearest byte value, with ties rounded up. Extra output bytes are untouched.
    pub fn downsample<'a>(self, output: &'a mut [u8]) -> Result<GrayImage<'a>, PyramidError> {
        let (width, height) = half_size(self.size());
        let output = output
            .get_mut(..width * height)
            .ok_or(PyramidError::OutputTooShort)?;
        let taps = [(-1, 1u16), (0, 2), (1, 1)];
        for (y, row) in output.chunks_exact_mut(width).enumerate() {
            for (x, pixel) in row.iter_mut().enumerate() {
                let mut sum = 0;
                for (dy, wy) in taps {
                    let sy = (2 * y).saturating_add_signed(dy).min(self.height - 1);
                    let source = &self.pixels[sy * self.stride..][..self.width];
                    for (dx, wx) in taps {
                        let sx = (2 * x).saturating_add_signed(dx).min(self.width - 1);
                        sum += u16::from(source[sx]) * wx * wy;
                    }
                }
                *pixel = ((sum + 8) / 16) as u8;
            }
        }
        Ok(GrayImage {
            pixels: output,
            width,
            height,
            stride: width,
        })
    }
}

/// Returns the packed storage required for exactly `levels` images.
///
/// Level zero is the original image. The final possible level is 1 by 1.
pub fn pyramid_len(size: (usize, usize), levels: usize) -> Result<usize, PyramidError> {
    if size.0 == 0 || size.1 == 0 {
        return Err(PyramidError::InvalidDimensions);
    }
    if levels == 0 {
        return Err(PyramidError::InvalidLevelCount);
    }

    let mut size = size;
    let mut total = 0usize;
    for level in 0..levels {
        let area = size
            .0
            .checked_mul(size.1)
            .ok_or(PyramidError::SizeOverflow)?;
        total = total.checked_add(area).ok_or(PyramidError::SizeOverflow)?;
        if size == (1, 1) && level != levels - 1 {
            return Err(PyramidError::InvalidLevelCount);
        }
        size = half_size(size);
    }
    Ok(total)
}
