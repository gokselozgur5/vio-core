//! One-to-one pairing of asynchronous stereo images by timestamp.

/// Which camera stream a timestamp belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

/// Why an image was not paired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscardReason {
    /// Same timestamp as the image before it in its own stream.
    RepeatedTimestamp,
    /// Every image of the other stream within the skew bound, if any, is used.
    NoUnusedPartnerWithinBound,
}

/// The fate of one image, or of one pair of images, by input index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Pair {
        left: usize,
        right: usize,
    },
    Discard {
        side: Side,
        index: usize,
        reason: DiscardReason,
    },
}

/// Why the streams cannot be paired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StereoPairError {
    /// The timestamp at `index` is earlier than the one before it.
    DecreasingTimestamp { side: Side, index: usize },
}
