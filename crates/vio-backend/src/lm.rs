use crate::WindowError;
use vio_math::VioError;

/// Limits and acceptance settings for a window optimization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LmOptions {
    pub max_trials: usize,
    pub initial_damping: f64,
    /// Minimum gain ratio in [0, 1). Accepted trials must also reduce cost.
    pub min_gain_ratio: f64,
    /// Largest absolute gradient entry treated as converged. Disabled by default.
    ///
    /// Compared with the largest absolute entry of the whole unscaled gradient,
    /// across rotation, position, velocity and bias columns alike. There is no
    /// per-block tolerance, so choose it for the smallest-magnitude block that
    /// has to settle.
    pub gradient_tolerance: Option<f64>,
    /// Largest absolute entry of an accepted step treated as small. Disabled by default.
    ///
    /// Compared with the largest absolute entry of the whole unscaled step,
    /// across rotation, position, velocity and bias columns alike. There is no
    /// per-block tolerance, so choose it for the smallest-magnitude block that
    /// has to settle.
    pub step_tolerance: Option<f64>,
    /// Largest cost reduction of an accepted step, as a fraction of the cost
    /// before that step, treated as no longer falling. It does not stop the loop
    /// while the undamped step at the accepted state predicts a reduction above
    /// this fraction of the cost. A singular Hessian is solved for that step
    /// with a damping of 1e-9 times its largest scaled diagonal entry. On by
    /// default at 1e-6.
    pub cost_tolerance: Option<f64>,
    /// Count of trials that ends the loop. A trial counts when its step was
    /// solved and rejected and its predicted reduction was at most
    /// `cost_tolerance` of the current cost, or at most the round-off floor while
    /// the current cost is itself at or below it, or not positive when
    /// `cost_tolerance` is `None`. The floor is 1e-24 of the first cost, and at least 1e-24. Any other
    /// solved step resets the count; singular attempts neither count nor reset it.
    /// On by default at 5.
    pub max_rejected: Option<usize>,
}

impl Default for LmOptions {
    fn default() -> Self {
        Self {
            max_trials: 20,
            initial_damping: 1e-3,
            min_gain_ratio: 1e-4,
            gradient_tolerance: None,
            step_tolerance: None,
            cost_tolerance: Some(1e-6),
            max_rejected: Some(5),
        }
    }
}

/// The outcome and damping adjustment of one attempted step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LmTrial {
    /// Actual reduction divided by undamped model reduction, when defined.
    pub gain_ratio: Option<f64>,
    /// Current cost minus candidate cost. Absent when the prediction is nonpositive,
    /// the candidate has an invalid projection, or no step was solved.
    pub actual_reduction: Option<f64>,
    /// Undamped model reduction, nonpositive values included. Absent without a step.
    pub predicted_reduction: Option<f64>,
    pub accepted: bool,
    pub damping: f64,
    pub next_damping: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LmStop {
    TrialLimit,
    SingularSystem,
    /// The gradient at the accepted state is within `gradient_tolerance`.
    Converged,
    /// An accepted step was within `step_tolerance` and the gradient did not converge.
    SmallStep,
    /// An accepted step reduced the cost by at most `cost_tolerance` of it, and
    /// neither the gradient nor the step met its own tolerance. The undamped step
    /// there, lightly damped if the Hessian is singular, promised no larger
    /// reduction, or could not be solved.
    SmallDecrease,
    /// `max_rejected` solved steps in a row were rejected, each with a predicted
    /// reduction of at most `cost_tolerance` of the current cost, or of at most
    /// the round-off floor while the current cost is no larger than that, or not
    /// positive when `cost_tolerance` is `None`. The floor is 1e-24 of the first
    /// cost, and at least 1e-24. The state is the last accepted one; unlike
    /// `SingularSystem`, each of those steps was solved.
    Stalled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LmError {
    Window(WindowError),
    Numerical(VioError),
}
