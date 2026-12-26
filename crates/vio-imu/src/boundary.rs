use crate::{interval::interval_ns, MotionSample};
use vio_math::{EstimatorScalar, Scalar, VioError};

/// The samples covering one image span, with endpoints that may be interpolated.
#[derive(Debug, Clone, Copy)]
pub struct ImageSpan<'a, T: Scalar = EstimatorScalar> {
    first: MotionSample<T>,
    interior: &'a [MotionSample<T>],
    last: MotionSample<T>,
}

impl<'a, T: Scalar> ImageSpan<'a, T> {
    /// Covers a trace from its first to its last sample.
    ///
    /// Returns `InvalidImuSample` for fewer than two samples,
    /// `NonMonotonicTimestamp` for unordered pairs, and `InvalidParameter`
    /// for a duration that overflows `i64`.
    pub fn new(samples: &'a [MotionSample<T>]) -> Result<Self, VioError> {
        let [first, interior @ .., last] = samples else {
            return Err(VioError::InvalidImuSample);
        };
        for pair in samples.windows(2) {
            interval_ns(pair[0].timestamp_ns, pair[1].timestamp_ns)?;
        }
        interval_ns(first.timestamp_ns, last.timestamp_ns)?;
        Ok(Self {
            first: *first,
            interior,
            last: *last,
        })
    }

    /// Nanoseconds covered by the span.
    pub fn duration_ns(&self) -> i64 {
        self.last.timestamp_ns - self.first.timestamp_ns
    }

    /// Yields each boundary and interior sample once, in time order.
    pub fn samples(&self) -> impl Iterator<Item = MotionSample<T>> + 'a {
        let last = (self.duration_ns() > 0).then_some(self.last);
        let interior = self.interior.iter().copied();
        core::iter::once(self.first).chain(interior).chain(last)
    }
}

macro_rules! impl_span {
    ($scalar:ty) => {
        impl ImageSpan<'_, $scalar> {
            /// Splits the span at an image timestamp. Both parts share one
            /// boundary sample, and an image on an end leaves that part empty.
            ///
            /// Returns `InvalidParameter` for a timestamp outside the span or
            /// between two samples.
            pub fn split_at(&self, image_ns: i64) -> Result<(Self, Self), VioError> {
                if image_ns < self.first.timestamp_ns || image_ns > self.last.timestamp_ns {
                    return Err(VioError::InvalidParameter);
                }
                // Interior samples strictly before and strictly after the image.
                let head = self.interior.partition_point(|s| s.timestamp_ns < image_ns);
                let tail = self
                    .interior
                    .partition_point(|s| s.timestamp_ns <= image_ns);
                let left = head.checked_sub(1).map_or(self.first, |i| self.interior[i]);
                let right = *self.interior.get(head).unwrap_or(&self.last);
                let boundary = if right.timestamp_ns == image_ns {
                    right
                } else if left.timestamp_ns == image_ns {
                    left
                } else {
                    return Err(VioError::InvalidParameter);
                };
                let before = Self {
                    interior: &self.interior[..head],
                    last: boundary,
                    ..*self
                };
                let after = Self {
                    first: boundary,
                    interior: &self.interior[tail..],
                    ..*self
                };
                Ok((before, after))
            }
        }
    };
}

impl_span!(f32);
impl_span!(f64);
