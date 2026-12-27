use crate::fast;
use crate::pyramid::GrayImage;

pub use crate::fast::{FastCorner, FastError};

const RING: [(isize, isize); 16] = [
    (0, -3),
    (1, -3),
    (2, -2),
    (3, -1),
    (3, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 3),
    (-1, 3),
    (-2, 2),
    (-3, 1),
    (-3, 0),
    (-3, -1),
    (-2, -2),
    (-1, -3),
];
const ARC_LEN: usize = 9;

/// Scores a center with the scalar FAST-9 kernel.
pub fn corner_score(image: GrayImage<'_>, x: usize, y: usize) -> u8 {
    fast::corner_score(image, x, y)
}

/// Detects FAST-9 corners with the scalar fallback path.
pub fn detect_corners_scalar(
    image: GrayImage<'_>,
    threshold: u8,
    output: &mut [FastCorner],
) -> Result<usize, FastError> {
    fast::detect_corners(image, threshold, output)
}

/// Detects FAST-9 corners by forwarding to the scalar detector of `fast.rs`.
///
/// The name is kept for callers. The score, suppression, output order and
/// error rules are those of `fast::detect_corners`.
pub fn detect_corners(
    image: GrayImage<'_>,
    threshold: u8,
    output: &mut [FastCorner],
) -> Result<usize, FastError> {
    fast::detect_corners(image, threshold, output)
}
