use core::num::NonZeroU64;

use crate::{interval::interval_ns, MotionIntegrator, MotionSample};
use vio_math::VioError;

/// Outcome of attempting to integrate a window with a maximum sample gap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GapOutcome {
    /// The entire window was integrated.
    Integrated,
    /// The window was rejected at the first interval exceeding the maximum.
    Gap {
        /// Timestamp of the sample before the gap.
        start_ns: i64,
        /// Timestamp of the sample after the gap.
        end_ns: i64,
    },
}

macro_rules! impl_bounded {
    ($scalar:ty) => {
        impl MotionIntegrator<$scalar> {
            /// Integrates a window if adjacent timestamps satisfy the inclusive maximum.
            /// An excessive interval returns its endpoints before propagation.
            /// Accepted windows follow `Self::integrate` rules. A gap or an error
            /// leaves the accumulator unchanged.
            pub fn integrate_bounded(
                &mut self,
                samples: &[MotionSample<$scalar>],
                max_gap_ns: NonZeroU64,
            ) -> Result<GapOutcome, VioError> {
                for pair in samples.windows(2) {
                    let start_ns = pair[0].timestamp_ns;
                    let end_ns = pair[1].timestamp_ns;
                    if interval_ns(start_ns, end_ns)? as u64 > max_gap_ns.get() {
                        return Ok(GapOutcome::Gap { start_ns, end_ns });
                    }
                }
                self.integrate(samples)?;
                Ok(GapOutcome::Integrated)
            }
        }
    };
}

impl_bounded!(f32);
impl_bounded!(f64);
