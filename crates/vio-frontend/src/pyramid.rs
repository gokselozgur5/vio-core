#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyramidError {
    InvalidDimensions,
    InvalidStride,
    SizeOverflow,
    InputTooShort,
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
