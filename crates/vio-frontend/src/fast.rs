use crate::pyramid::GrayImage;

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

/// Scores a center on a radius-three FAST ring.
///
/// The score is the largest minimum contrast across all circular runs of nine
/// pixels of the same polarity relative to the center. Unscorable centers
/// and centers without a qualifying run have score zero.
pub fn corner_score(image: GrayImage<'_>, x: usize, y: usize) -> u8 {
    let (width, height) = image.size();
    if !(3..width.saturating_sub(3)).contains(&x) || !(3..height.saturating_sub(3)).contains(&y) {
        return 0;
    }

    let center = image.row(y).unwrap()[x];
    let mut ring = [0; RING.len() + ARC_LEN - 1];
    let (samples, wrap) = ring.split_at_mut(RING.len());
    for (sample, (dx, dy)) in samples.iter_mut().zip(RING) {
        *sample = image.row(y.wrapping_add_signed(dy)).unwrap()[x.wrapping_add_signed(dx)];
    }
    wrap.copy_from_slice(&samples[..ARC_LEN - 1]);

    let mut score = 0;
    for arc in ring.windows(ARC_LEN) {
        let (mut darkest, mut brightest) = (u8::MAX, u8::MIN);
        for &sample in arc {
            darkest = darkest.min(sample);
            brightest = brightest.max(sample);
        }
        score = score.max(darkest.saturating_sub(center));
        score = score.max(center.saturating_sub(brightest));
    }
    score
}

/// A retained FAST corner in visible-image coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FastCorner {
    pub x: usize,
    pub y: usize,
    pub score: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastError {
    OutputTooShort,
}

/// Writes FAST-9 corners in ascending (y, x) order and returns their count.
///
/// A score must strictly exceed the threshold. Any of the eight neighboring
/// centers suppresses a corner if it has a higher score, or an equal score and
/// an earlier (y, x) coordinate. Only centers with a complete ring are eligible.
///
/// When capacity runs out, returns an error and leaves the written prefix in
/// place. On success, unused output entries are untouched.
pub fn detect_corners(
    image: GrayImage<'_>,
    threshold: u8,
    output: &mut [FastCorner],
) -> Result<usize, FastError> {
    let (width, height) = image.size();
    let mut count = 0;
    for y in 3..height.saturating_sub(3) {
        for x in 3..width.saturating_sub(3) {
            let score = corner_score(image, x, y);
            if score <= threshold {
                continue;
            }
            let suppressed = (y - 1..=y + 1).any(|ny| {
                (x - 1..=x + 1).any(|nx| {
                    let neighbor = corner_score(image, nx, ny);
                    neighbor > score || (neighbor == score && (ny, nx) < (y, x))
                })
            });
            if !suppressed {
                *output.get_mut(count).ok_or(FastError::OutputTooShort)? =
                    FastCorner { x, y, score };
                count += 1;
            }
        }
    }
    Ok(count)
}
