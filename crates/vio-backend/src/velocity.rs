use crate::{alignment::AlignedInterval, DynamicError, DynamicEstimate};
use vio_math::Vec3;

/// Replays the velocity reconstruction before publishing any output.
pub(crate) fn recover_velocities<I>(
    replay: impl Fn() -> I,
    estimate: DynamicEstimate,
    output: &mut [Vec3<f64>],
) -> Result<(), DynamicError>
where
    I: Iterator<Item = Result<AlignedInterval, DynamicError>>,
{
    let gravity = estimate.gravity.into_rows();
    let last = output.len() - 2;
    for publish in [false, true] {
        for (index, interval) in replay().enumerate() {
            let interval = interval?;
            let start = core::array::from_fn(|i| {
                [estimate.scale * interval.visual_rate[i]
                    - interval.inertial_rate[i]
                    - 0.5 * gravity[i][0] * interval.dt]
            });
            let end = core::array::from_fn(|i| {
                [start[i][0] + interval.delta_velocity[i] + gravity[i][0] * interval.dt]
            });
            if !start.iter().chain(&end).all(|[x]| x.is_finite()) {
                return Err(DynamicError::NonFiniteMeasurement);
            }
            if publish {
                output[index] = Vec3::from_rows(start);
                if index == last {
                    output[index + 1] = Vec3::from_rows(end);
                }
            }
        }
    }
    Ok(())
}
