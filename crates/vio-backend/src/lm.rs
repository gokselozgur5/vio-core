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
}

impl Default for LmOptions {
    fn default() -> Self {
        Self {
            max_trials: 20,
            initial_damping: 1e-3,
            min_gain_ratio: 1e-4,
            gradient_tolerance: None,
            step_tolerance: None,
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LmError {
    Window(WindowError),
    Numerical(VioError),
}
