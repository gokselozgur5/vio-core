use crate::{interval::interval_ns, MotionIntegrator, MotionSample};
use vio_math::{EstimatorScalar, Scalar, Vec3, VioError};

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
            /// boundary sample: the sample at that time, or the linear
            /// interpolation of the two that bracket it. An image on an end
            /// leaves that part empty.
            ///
            /// An interpolated boundary is a weighted sum of its two neighbours,
            /// but covariance propagation takes it as an independent sample.
            /// To first order and for independent samples, the true covariance
            /// of either part is therefore up to twice the reported one. The
            /// parts also share noise. That correlation is not reported, so
            /// their covariances must not be combined as independent. See
            /// `docs/VERIFICATION.md`, section 7.
            ///
            /// Returns `InvalidParameter` for a timestamp outside the span.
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
                    let elapsed = (image_ns - left.timestamp_ns) as f64;
                    let weight = elapsed / (right.timestamp_ns - left.timestamp_ns) as f64;
                    let weight = weight as $scalar;
                    let lerp = |a: Vec3<$scalar>, b: Vec3<$scalar>| {
                        let (a, b) = (a.into_rows(), b.into_rows());
                        Vec3::from_rows(core::array::from_fn(|i| {
                            // Weighting equal readings can round past them.
                            if a[i][0] == b[i][0] {
                                [a[i][0]]
                            } else {
                                let (a, b) = (a[i][0], b[i][0]);
                                let value = (1.0 - weight) * a + weight * b;
                                let (low, high) = if a <= b { (a, b) } else { (b, a) };
                                // The sum rounds twice and can leave the interval.
                                // Plain comparisons let a NaN through to integrate.
                                [if value > high {
                                    high
                                } else if value < low {
                                    low
                                } else {
                                    value
                                }]
                            }
                        }))
                    };
                    MotionSample {
                        timestamp_ns: image_ns,
                        angular_velocity: lerp(left.angular_velocity, right.angular_velocity),
                        acceleration: lerp(left.acceleration, right.acceleration),
                    }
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

            /// Adds the span to the integrator, following
            /// `MotionIntegrator::integrate`. An empty span adds nothing, and an
            /// error leaves the integrator unchanged.
            pub fn integrate(
                &self,
                integrator: &mut MotionIntegrator<$scalar>,
            ) -> Result<(), VioError> {
                let mut next = integrator.clone();
                let mut start = self.first;
                for end in self.samples().skip(1) {
                    next.integrate(&[start, end])?;
                    start = end;
                }
                *integrator = next;
                Ok(())
            }
        }
    };
}

impl_span!(f32);
impl_span!(f64);
