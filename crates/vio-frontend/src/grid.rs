use core::cmp::Reverse;

use crate::fast::FastCorner;
use crate::pyramid::GrayImage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridError {
    InvalidCellSize,
    SizeOverflow,
    OutsideImage,
    OutputTooShort,
}

/// Failure while selecting candidates through an exclusion mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskedGridError {
    MaskShapeMismatch,
    Selection(GridError),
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

impl FeatureGrid {
    /// Retains up to `quota` candidates per cell in row-major cell order.
    ///
    /// Within a cell, higher scores rank first and ties use ascending (y, x).
    /// Output requires `output_capacity` entries. Errors and unused entries
    /// leave output untouched. A zero quota still validates coordinates.
    pub fn select(
        &self,
        candidates: &[FastCorner],
        quota: usize,
        output: &mut [FastCorner],
    ) -> Result<usize, GridError> {
        self.select_eligible(candidates, quota, output, |_| true)
    }

    /// Selects candidates whose mask pixel is zero, using the mask's row stride.
    /// The mask must match the image dimensions. The output capacity and
    /// coordinate validation rules are the same as for [Self::select].
    pub fn select_masked(
        &self,
        candidates: &[FastCorner],
        quota: usize,
        mask: GrayImage<'_>,
        output: &mut [FastCorner],
    ) -> Result<usize, MaskedGridError> {
        if mask.size() != self.image_size {
            return Err(MaskedGridError::MaskShapeMismatch);
        }
        self.select_eligible(candidates, quota, output, |corner| {
            mask.row(corner.y).unwrap()[corner.x] == 0
        })
        .map_err(MaskedGridError::Selection)
    }

    fn select_eligible(
        &self,
        candidates: &[FastCorner],
        quota: usize,
        output: &mut [FastCorner],
        eligible: impl Fn(&FastCorner) -> bool,
    ) -> Result<usize, GridError> {
        let capacity = self.output_capacity(candidates.len(), quota)?;
        if output.len() < capacity {
            return Err(GridError::OutputTooShort);
        }
        for corner in candidates {
            self.cell_index(corner.x, corner.y)?;
        }
        if capacity == 0 {
            return Ok(0);
        }

        let cell = |corner: &FastCorner| self.cell_index(corner.x, corner.y).unwrap();
        let rank = |corner: &FastCorner| (Reverse(corner.score), corner.y, corner.x);
        let mut count = 0;
        for &corner in candidates.iter().filter(|corner| eligible(corner)) {
            let index = cell(&corner);
            let start = output[..count].partition_point(|entry| cell(entry) < index);
            let end = start + output[start..count].partition_point(|entry| cell(entry) == index);
            let insert =
                start + output[start..end].partition_point(|entry| rank(entry) <= rank(&corner));
            if end - start < quota {
                output.copy_within(insert..count, insert + 1);
                count += 1;
            } else if insert < end {
                output.copy_within(insert..end - 1, insert + 1);
            } else {
                continue;
            }
            output[insert] = corner;
        }
        Ok(count)
    }
}
