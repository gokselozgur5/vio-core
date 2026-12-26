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
}
