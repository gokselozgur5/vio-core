//! Rotated binary descriptors from a pinned sample-pair pattern.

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
