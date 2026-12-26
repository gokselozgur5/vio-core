//! Optical-flow starting position from a known relative rotation.

/// Starting position for tracking at one pyramid level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowSeed {
    /// Pixel coordinates at the requested level.
    pub pixel: (f64, f64),
    /// False when `pixel` is the unrotated previous position.
    pub used_prior: bool,
}
