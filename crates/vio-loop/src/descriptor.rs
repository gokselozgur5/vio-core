//! Rotated binary descriptors from a pinned sample-pair pattern.

/// Packed descriptor length in bytes. Eight comparisons fill one byte.
pub const DESCRIPTOR_BYTES: usize = 1;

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
