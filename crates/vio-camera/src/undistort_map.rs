use vio_math::Scalar;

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
