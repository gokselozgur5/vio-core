use vio_math::{Scalar, VioError};

/// Calibrated pinhole camera with focal lengths and principal point in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pinhole<T: Scalar> {
    fx: T,
    fy: T,
    cx: T,
    cy: T,
}

impl<T: Scalar> Pinhole<T> {
    /// Constructs a camera from finite intrinsics and strictly positive focal lengths.
    ///
    /// Returns [`VioError::NonFiniteInput`] for non-finite intrinsics and
    /// [`VioError::InvalidParameter`] for nonpositive focal lengths.
    pub fn new(fx: T, fy: T, cx: T, cy: T) -> Result<Self, VioError> {
        if ![fx, fy, cx, cy].into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        if fx <= T::ZERO || fy <= T::ZERO {
            return Err(VioError::InvalidParameter);
        }
        Ok(Self { fx, fy, cx, cy })
    }

    /// Returns the intrinsics in the order `[fx, fy, cx, cy]`.
    pub fn intrinsics(&self) -> [T; 4] {
        [self.fx, self.fy, self.cx, self.cy]
    }
}
