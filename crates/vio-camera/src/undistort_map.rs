use vio_math::{Scalar, VioError};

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

/// Validates remapping storage before any destination pixel is written.
pub fn fill_undistort_map<T: Scalar>(
    width: usize,
    height: usize,
    output: &mut [RemapSample<T>],
) -> Result<(), VioError> {
    table_len(width, height, output.len())?;
    Ok(())
}
