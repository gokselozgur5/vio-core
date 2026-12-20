use crate::fast::{self, FastCorner, FastError};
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
const LANES: usize = 8;

fn load_lanes(row: &[u8], start: usize) -> [u8; LANES] {
    let mut lanes = [0; LANES];
    lanes.copy_from_slice(&row[start..start + LANES]);
    lanes
}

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
