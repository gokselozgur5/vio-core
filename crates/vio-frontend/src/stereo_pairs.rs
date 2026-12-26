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

/// Yields one [Decision] per step, oldest image first, without allocating.
///
/// Images are paired earliest first, not nearest first: the two oldest unused
/// images pair when their skew is within the inclusive bound, otherwise the
/// older one is discarded. This gives the largest possible number of pairs.
/// Every input index appears in exactly one decision.
#[derive(Debug, Clone)]
pub struct StereoPairer<'a> {
    left: &'a [i64],
    right: &'a [i64],
    max_skew: u64,
    next_left: usize,
    next_right: usize,
}

impl<'a> StereoPairer<'a> {
    /// Both streams must be in nondecreasing timestamp order. The timestamps
    /// and `max_skew` share one unit. The left stream is checked first.
    ///
    /// `max_skew` should be less than half the shortest frame period of either
    /// stream. With a larger bound, a dropped image can shift the pairs that
    /// follow it onto images from different exposures. This is not checked.
    pub fn new(left: &'a [i64], right: &'a [i64], max_skew: u64) -> Result<Self, StereoPairError> {
        for (side, stamps) in [(Side::Left, left), (Side::Right, right)] {
            if let Some(before) = stamps.windows(2).position(|pair| pair[1] < pair[0]) {
                let index = before + 1;
                return Err(StereoPairError::DecreasingTimestamp { side, index });
            }
        }
        Ok(Self {
            left,
            right,
            max_skew,
            next_left: 0,
            next_right: 0,
        })
    }
}

impl Iterator for StereoPairer<'_> {
    type Item = Decision;

    fn next(&mut self) -> Option<Decision> {
        let (i, j) = (self.next_left, self.next_right);
        let repeated =
            |stamps: &[i64], at: usize| at > 0 && stamps.get(at) == Some(&stamps[at - 1]);
        let (side, reason) = if repeated(self.left, i) {
            (Side::Left, DiscardReason::RepeatedTimestamp)
        } else if repeated(self.right, j) {
            (Side::Right, DiscardReason::RepeatedTimestamp)
        } else {
            let side = match (self.left.get(i), self.right.get(j)) {
                (Some(&left), Some(&right)) if left.abs_diff(right) <= self.max_skew => {
                    self.next_left += 1;
                    self.next_right += 1;
                    return Some(Decision::Pair { left: i, right: j });
                }
                (Some(left), Some(right)) if left < right => Side::Left,
                (_, Some(_)) => Side::Right,
                (Some(_), None) => Side::Left,
                (None, None) => return None,
            };
            (side, DiscardReason::NoUnusedPartnerWithinBound)
        };
        let next = match side {
            Side::Left => &mut self.next_left,
            Side::Right => &mut self.next_right,
        };
        let index = *next;
        *next += 1;
        Some(Decision::Discard {
            side,
            index,
            reason,
        })
    }
}

impl core::iter::FusedIterator for StereoPairer<'_> {}
