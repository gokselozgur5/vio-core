use crate::{DynamicError, DynamicInterval};
use vio_math::{So3, Vec3};

pub(crate) struct AlignedInterval {
    pub dt: f64,
    pub visual_rate: [f64; 3],
    visual_rate_roundoff: f64,
    pub inertial_rate: [f64; 3],
    pub delta_velocity: [f64; 3],
}

impl AlignedInterval {
    pub(crate) fn new(
        interval: &DynamicInterval,
        positions: &[Vec3<f64>],
        rotation: &mut So3<f64>,
    ) -> Result<Self, DynamicError> {
        let [start, end] = interval.span_ns;
        let duration = end
            .checked_sub(start)
            .filter(|&ns| ns > 0)
            .ok_or(DynamicError::InvalidSpan)?;
        let dt = duration as f64 * 1e-9;
        let [a, b] = [positions[0].into_rows(), positions[1].into_rows()];
        let visual_rate = core::array::from_fn(|i| (b[i][0] - a[i][0]) / dt);
        let visual_rate_roundoff = a
            .into_iter()
            .chain(b)
            .map(|[x]| x.abs())
            .fold(0.0, f64::max)
            * (2.0 * f64::EPSILON / dt);
        let rotate = |vector: &Vec3<f64>| {
            rotation
                .act(vector)
                .map(|v| v.into_rows().map(|[x]| x))
                .map_err(|_| DynamicError::NonFiniteMeasurement)
        };
        let inertial_rate = rotate(&interval.delta.position)?.map(|x| x / dt);
        let delta_velocity = rotate(&interval.delta.velocity)?;
        *rotation = rotation
            .compose(&interval.delta.rotation)
            .map_err(DynamicError::Rotation)?;
        if !visual_rate
            .into_iter()
            .chain(inertial_rate)
            .chain(delta_velocity)
            .all(f64::is_finite)
        {
            return Err(DynamicError::NonFiniteMeasurement);
        }
        Ok(Self {
            dt,
            visual_rate,
            visual_rate_roundoff,
            inertial_rate,
            delta_velocity,
        })
    }
}

/// Replays calibrated intervals with the inertial right-composition convention.
pub(crate) fn aligned<'a>(
    positions: &'a [Vec3<f64>],
    intervals: &'a [DynamicInterval],
    mut rotation: So3<f64>,
) -> impl Iterator<Item = Result<AlignedInterval, DynamicError>> + 'a {
    positions
        .windows(2)
        .zip(intervals)
        .map(move |(pair, interval)| AlignedInterval::new(interval, pair, &mut rotation))
}

impl AlignedInterval {
    pub(crate) fn accelerations(&self, next: &Self) -> ([f64; 3], [f64; 3], f64) {
        // Subtract adjacent interval-average rates to eliminate velocity.
        let midpoint_dt = 0.5 * (self.dt + next.dt);
        let visual =
            core::array::from_fn(|i| (next.visual_rate[i] - self.visual_rate[i]) / midpoint_dt);
        let inertial = core::array::from_fn(|i| {
            (next.inertial_rate[i] - self.inertial_rate[i] + self.delta_velocity[i]) / midpoint_dt
        });
        // Bound the acceleration error from differencing rounded positions
        // before allowing small visual changes to count as excitation.
        let roundoff = (self.visual_rate_roundoff + next.visual_rate_roundoff) / midpoint_dt;
        (visual, inertial, roundoff)
    }
}
