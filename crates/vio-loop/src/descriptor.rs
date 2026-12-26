//! Rotated binary descriptors from a pinned sample-pair pattern.

use vio_frontend::patch::{sample_bilinear, PatchError};
use vio_frontend::pyramid::GrayImage;
use vio_math::{checked_atan2, checked_sin_cos};

/// Packed descriptor length in bytes. Eight comparisons fill one byte.
pub const DESCRIPTOR_BYTES: usize = 1;

/// Pinned sample pairs as `(ax, ay, bx, by)` offsets in pixels from the keypoint.
///
/// Pair `i` produces comparison bit `i`. Offsets are rotated with the keypoint
/// angle before bilinear sampling.
pub const PATTERN: [(i8, i8, i8, i8); 8] = [
    (-3, 0, 3, 0),
    (0, -3, 0, 3),
    (-2, -2, 2, 2),
    (-2, 2, 2, -2),
    (-3, -1, 3, 1),
    (-1, -3, 1, 3),
    (3, 0, -3, 0),
    (0, 3, 0, -3),
];

/// Failure while extracting a rotated binary descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BriefError {
    NonFiniteInput,
    IncompleteSupport,
}

/// Packed BRIEF bits for one image keypoint.
///
/// Comparison `i` occupies bit `i % 8` of byte `i / 8`, least-significant bit
/// first. A bit is set when the first sample is strictly darker than the second.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BriefDescriptor {
    pub bytes: [u8; DESCRIPTOR_BYTES],
}

/// Computes an intensity-moment orientation in radians for BRIEF extraction.
///
/// Samples integer offsets from the center inside the disk with squared
/// radius 10, which contains every rotated BRIEF offset. Positive angles
/// turn from right toward down. A zero moment returns positive zero.
/// Every sampled position requires complete bilinear support.
pub fn patch_orientation(image: GrayImage<'_>, (cx, cy): (f64, f64)) -> Result<f64, BriefError> {
    let (mut mx, mut my) = (0.0, 0.0);
    for x in 0_i32..=3 {
        for y in -3_i32..=3 {
            if x * x + y * y > 10 || (x == 0 && y <= 0) {
                continue;
            }
            // Pair opposite offsets so constant intensities cancel exactly.
            let (x, y) = (f64::from(x), f64::from(y));
            let delta = sample_intensity(image, (cx + x, cy + y))?
                - sample_intensity(image, (cx - x, cy - y))?;
            mx += x * delta;
            my += y * delta;
        }
    }
    if mx == 0.0 && my == 0.0 {
        return Ok(0.0);
    }
    checked_atan2(my, mx).map_err(|_| BriefError::NonFiniteInput)
}

/// Extracts a rotated BRIEF descriptor at a keypoint.
///
/// `angle` is in radians. Pattern offsets rotate by
/// `(x, y) -> (x cos - y sin, x sin + y cos)` in image coordinates.
/// Every rotated sample needs bilinear support. Errors write nothing.
pub fn extract_brief(
    image: GrayImage<'_>,
    center: (f64, f64),
    angle: f64,
) -> Result<BriefDescriptor, BriefError> {
    if !center.0.is_finite() || !center.1.is_finite() {
        return Err(BriefError::NonFiniteInput);
    }
    let (sin, cos) = checked_sin_cos(angle).map_err(|_| BriefError::NonFiniteInput)?;
    let mut bytes = [0u8; DESCRIPTOR_BYTES];
    for (index, &(ax, ay, bx, by)) in PATTERN.iter().enumerate() {
        let first = sample_rotated(image, center, (ax, ay), (sin, cos))?;
        let second = sample_rotated(image, center, (bx, by), (sin, cos))?;
        if first < second {
            bytes[index / 8] |= 1 << (index % 8);
        }
    }
    Ok(BriefDescriptor { bytes })
}

fn sample_rotated(
    image: GrayImage<'_>,
    (cx, cy): (f64, f64),
    (ox, oy): (i8, i8),
    (sin, cos): (f64, f64),
) -> Result<f64, BriefError> {
    let (x, y) = (f64::from(ox), f64::from(oy));
    sample_intensity(image, (cx + x * cos - y * sin, cy + x * sin + y * cos))
}

fn sample_intensity(image: GrayImage<'_>, position: (f64, f64)) -> Result<f64, BriefError> {
    sample_bilinear(image, position)
        .map(|value| value.intensity)
        .map_err(|error| match error {
            PatchError::NonFiniteOrigin => BriefError::NonFiniteInput,
            _ => BriefError::IncompleteSupport,
        })
}

/// Returns the number of differing bits between two packed BRIEF descriptors.
pub fn hamming_distance(first: &BriefDescriptor, second: &BriefDescriptor) -> u32 {
    first
        .bytes
        .iter()
        .zip(second.bytes)
        .map(|(&left, right)| (left ^ right).count_ones())
        .sum()
}

/// Returns the index and distance of the unique closest descriptor.
/// Indices refer to the input order. Empty input and a tie for the lowest
/// distance both return `None`, including multiple exact matches.
pub fn nearest_descriptor(
    query: &BriefDescriptor,
    candidates: &[BriefDescriptor],
) -> Option<(usize, u32)> {
    let (index, best, runner_up) = ranked_distances(query, candidates)?;
    (best < runner_up).then_some((index, best))
}

/// Yields reciprocal BRIEF matches as `(left_index, right_index)` in left
/// input order without allocating.
///
/// Each direction requires a runner-up and a strict
/// `best < max_ratio * runner_up` comparison of Hamming distances.
/// Equal best distances are rejected, including two exact matches.
/// A unique zero-distance best passes against a positive runner-up.
/// Ratios outside the finite interval `(0, 1]` yield no matches.
pub fn reciprocal_matches<'a>(
    left: &'a [BriefDescriptor],
    right: &'a [BriefDescriptor],
    max_ratio: f64,
) -> impl Iterator<Item = (usize, usize)> + 'a {
    let valid = max_ratio > 0.0 && max_ratio <= 1.0 && left.len() >= 2 && right.len() >= 2;
    left.iter()
        .enumerate()
        .filter_map(move |(left_index, query)| {
            if !valid {
                return None;
            }
            let right_index = ratio_neighbor(query, right, max_ratio)?;
            let reverse_index = ratio_neighbor(&right[right_index], left, max_ratio)?;
            (left_index == reverse_index).then_some((left_index, right_index))
        })
}

// The caller has already checked the ratio and that candidates has a runner-up.
fn ratio_neighbor(
    query: &BriefDescriptor,
    candidates: &[BriefDescriptor],
    max_ratio: f64,
) -> Option<usize> {
    let (index, best, runner_up) = ranked_distances(query, candidates)?;
    (f64::from(best) < max_ratio * f64::from(runner_up)).then_some(index)
}

// A missing runner-up is represented by a distance above any BRIEF distance.
fn ranked_distances(
    query: &BriefDescriptor,
    candidates: &[BriefDescriptor],
) -> Option<(usize, u32, u32)> {
    let mut best_distance = u32::MAX;
    let mut runner_up = u32::MAX;
    let mut best_index = None;
    for (index, candidate) in candidates.iter().enumerate() {
        let distance = hamming_distance(query, candidate);
        if distance < best_distance {
            runner_up = best_distance;
            best_distance = distance;
            best_index = Some(index);
        } else {
            runner_up = runner_up.min(distance);
        }
    }
    best_index.map(|index| (index, best_distance, runner_up))
}
