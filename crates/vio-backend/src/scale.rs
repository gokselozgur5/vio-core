/// Fits inertial acceleration = scale * visual acceleration - gravity.
#[derive(Default)]
pub(crate) struct ScaleFit {
    count: f64,
    visual_mean: [f64; 3],
    inertial_mean: [f64; 3],
    variance: f64,
    covariance: f64,
}

impl ScaleFit {
    pub(crate) fn push(&mut self, visual: [f64; 3], inertial: [f64; 3]) {
        self.count += 1.0;
        for (axis, (visual, inertial)) in visual.into_iter().zip(inertial).enumerate() {
            let dx = visual - self.visual_mean[axis];
            let dy = inertial - self.inertial_mean[axis];
            self.visual_mean[axis] += dx / self.count;
            self.inertial_mean[axis] += dy / self.count;
            self.variance += dx * (visual - self.visual_mean[axis]);
            self.covariance += dx * (inertial - self.inertial_mean[axis]);
        }
    }
}
