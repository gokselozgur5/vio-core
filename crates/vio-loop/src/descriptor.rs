//! Rotated binary descriptors from a pinned sample-pair pattern.

use vio_frontend::patch::{sample_bilinear, PatchError};
use vio_frontend::pyramid::GrayImage;
use vio_math::checked_sin_cos;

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
    let sample = sample_bilinear(image, (cx + x * cos - y * sin, cy + x * sin + y * cos));
    sample
        .map(|value| value.intensity)
        .map_err(|error| match error {
            PatchError::NonFiniteOrigin => BriefError::NonFiniteInput,
            _ => BriefError::IncompleteSupport,
        })
}
