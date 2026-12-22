use crate::{DynamicError, DynamicEstimate};
use vio_math::Vec3;

/// Regresses visual acceleration against inertial acceleration and inverts the slope.
#[derive(Default)]
pub(crate) struct ScaleFit {
    count: f64,
    visual_mean: [f64; 3],
    inertial_mean: [f64; 3],
    visual_variance: f64,
    inertial_variance: f64,
    covariance: f64,
    roundoff: f64,
}

impl ScaleFit {
    pub(crate) fn push(&mut self, visual: [f64; 3], inertial: [f64; 3], roundoff: f64) {
        self.count += 1.0;
        self.roundoff = self.roundoff.max(roundoff);
        for (axis, (visual, inertial)) in visual.into_iter().zip(inertial).enumerate() {
            let dx = visual - self.visual_mean[axis];
            let dy = inertial - self.inertial_mean[axis];
            self.visual_mean[axis] += dx / self.count;
            self.inertial_mean[axis] += dy / self.count;
            let centered_inertial = inertial - self.inertial_mean[axis];
            self.visual_variance += dx * (visual - self.visual_mean[axis]);
            self.inertial_variance += dy * centered_inertial;
            self.covariance += dx * centered_inertial;
        }
    }

    pub(crate) fn solve(self) -> Result<DynamicEstimate, DynamicError> {
        let mean_energy: f64 = self.visual_mean.iter().map(|x| x * x).sum();
        let visual_variance = self.visual_variance / self.count;
        if ![
            visual_variance,
            mean_energy,
            self.inertial_variance,
            self.covariance,
        ]
        .into_iter()
        .chain(self.inertial_mean)
        .all(f64::is_finite)
        {
            return Err(DynamicError::NonFiniteMeasurement);
        }
        // Centering removes the three gravity columns. The remaining scale
        // column must retain at least one millionth of its RMS magnitude.
        if visual_variance <= (1e-12 * mean_energy).max(self.roundoff * self.roundoff) {
            return Err(DynamicError::Unobservable);
        }
        if self.covariance <= 0.0 {
            return Err(DynamicError::NonPositiveScale);
        }
        // Treat inertial increments as accurate so visual position noise affects
        // the response, where it does not inflate the regressor variance.
        let scale = self.inertial_variance / self.covariance;
        let gravity =
            core::array::from_fn(|i| [scale * self.visual_mean[i] - self.inertial_mean[i]]);
        if !scale.is_finite() || !gravity.iter().all(|[x]| x.is_finite()) {
            return Err(DynamicError::NonFiniteMeasurement);
        }
        if scale <= 0.0 {
            return Err(DynamicError::NonPositiveScale);
        }
        Ok(DynamicEstimate {
            scale,
            gravity: Vec3::from_rows(gravity),
        })
    }
}
