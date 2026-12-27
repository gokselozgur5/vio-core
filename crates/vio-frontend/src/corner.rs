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
const LANES: usize = 8;

fn load_lanes(row: &[u8], start: usize) -> [u8; LANES] {
    let mut lanes = [0; LANES];
    lanes.copy_from_slice(&row[start..start + LANES]);
    lanes
}

fn score_lanes(image: GrayImage<'_>, x: usize, y: usize) -> [u8; LANES] {
    let centers = load_lanes(image.row(y).unwrap(), x);
    let mut ring = [[0; LANES]; RING.len()];
    for (slot, (dx, dy)) in ring.iter_mut().zip(RING) {
        let row = image.row(y.wrapping_add_signed(dy)).unwrap();
        *slot = load_lanes(row, x.wrapping_add_signed(dx));
    }

    let mut scores = [0; LANES];
    for start in 0..RING.len() {
        let mut darkest = [u8::MAX; LANES];
        let mut brightest = [u8::MIN; LANES];
        for offset in 0..ARC_LEN {
            let samples = ring[(start + offset) % RING.len()];
            for lane in 0..LANES {
                darkest[lane] = darkest[lane].min(samples[lane]);
                brightest[lane] = brightest[lane].max(samples[lane]);
            }
        }
        for lane in 0..LANES {
            scores[lane] = scores[lane].max(darkest[lane].saturating_sub(centers[lane]));
            scores[lane] = scores[lane].max(centers[lane].saturating_sub(brightest[lane]));
        }
    }
    scores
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

fn retain_corner(
    image: GrayImage<'_>,
    x: usize,
    y: usize,
    score: u8,
    threshold: u8,
    output: &mut [FastCorner],
    count: &mut usize,
) -> Result<(), FastError> {
    if score <= threshold {
        return Ok(());
    }
    let suppressed = (y - 1..=y + 1).any(|ny| {
        (x - 1..=x + 1).any(|nx| {
            let neighbor = corner_score(image, nx, ny);
            neighbor > score || (neighbor == score && (ny, nx) < (y, x))
        })
    });
    if !suppressed {
        *output.get_mut(*count).ok_or(FastError::OutputTooShort)? = FastCorner { x, y, score };
        *count += 1;
    }
    Ok(())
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
