use crate::pyramid::GrayImage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridError {
    InvalidCellSize,
    SizeOverflow,
    OutsideImage,
    OutputTooShort,
}

/// A grid of fixed pixel rectangles covering the visible image.
#[derive(Debug, Clone, Copy)]
pub struct FeatureGrid {
    image_size: (usize, usize),
    cell_size: (usize, usize),
    shape: (usize, usize),
}

impl FeatureGrid {
    /// Uses (width, height) cell dimensions. Right and bottom cells may be partial.
    pub fn new(image: GrayImage<'_>, cell_size: (usize, usize)) -> Result<Self, GridError> {
        if cell_size.0 == 0 || cell_size.1 == 0 {
            return Err(GridError::InvalidCellSize);
        }
        let image_size = image.size();
        let shape = (
            image_size.0.div_ceil(cell_size.0),
            image_size.1.div_ceil(cell_size.1),
        );
        shape
            .0
            .checked_mul(shape.1)
            .ok_or(GridError::SizeOverflow)?;
        Ok(Self {
            image_size,
            cell_size,
            shape,
        })
    }

    /// Returns the row-major cell index for a visible pixel.
    pub fn cell_index(&self, x: usize, y: usize) -> Result<usize, GridError> {
        if x >= self.image_size.0 || y >= self.image_size.1 {
            return Err(GridError::OutsideImage);
        }
        Ok((y / self.cell_size.1) * self.shape.0 + x / self.cell_size.0)
    }
}

impl FeatureGrid {
    /// Returns the output capacity needed to select from a candidate slice.
    pub fn output_capacity(
        &self,
        candidate_count: usize,
        quota: usize,
    ) -> Result<usize, GridError> {
        let slots = (self.shape.0 * self.shape.1)
            .checked_mul(quota)
            .ok_or(GridError::SizeOverflow)?;
        Ok(slots.min(candidate_count))
    }
}
