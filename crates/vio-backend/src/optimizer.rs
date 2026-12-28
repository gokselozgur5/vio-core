use crate::state_scale::validate_scale;
use crate::{FrameHandle, KeyframeWindow, LmError, LmOptions, LmStop, LmTrial, NormalEquations};
use vio_math::VioError;

/// Cost, as a fraction of the first cost, at or below which it is round-off:
/// a relative residual of 1e-12, squared. A first cost below one counts as one:
/// round-off of the residuals follows the observations, not the first cost.
const ROUND_OFF_COST_RATIO: f64 = 1e-24;

impl<const W: usize> KeyframeWindow<W, f64> {
    /// Optimizes selected live frames, with 15 right-tangent columns per handle.
    /// The evaluator must return the same objective and column order on each call.
    /// Trial records cover completed trials. Errors preserve the last accepted state.
    pub fn optimize_lm<const N: usize>(
        &mut self,
        frames: &[FrameHandle],
        options: LmOptions,
        evaluate: impl FnMut(&Self) -> Result<NormalEquations<N>, LmError>,
        observe: impl FnMut(LmTrial),
    ) -> Result<LmStop, LmError> {
        self.optimize_lm_report(frames, options, evaluate, observe)
            .map(|(stop, _)| stop)
    }

    /// Same as [`Self::optimize_lm`], also returning the last accepted cost.
    pub fn optimize_lm_report<const N: usize>(
        &mut self,
        frames: &[FrameHandle],
        options: LmOptions,
        evaluate: impl FnMut(&Self) -> Result<NormalEquations<N>, LmError>,
        observe: impl FnMut(LmTrial),
    ) -> Result<(LmStop, f64), LmError> {
        self.optimize_lm_scaled_report(frames, &[1.0; N], options, evaluate, observe)
    }

    /// Same as [`Self::optimize_lm_report`], solving each damped step in the units
    /// given by `scale`, as [`NormalEquations::scaled_damped_step`] does.
    /// The stop tolerances apply to the unscaled gradient and step.
    /// A non-finite, zero or negative scale is refused before the first evaluation.
    pub fn optimize_lm_scaled_report<const N: usize>(
        &mut self,
        frames: &[FrameHandle],
        scale: &[f64; N],
        options: LmOptions,
        mut evaluate: impl FnMut(&Self) -> Result<NormalEquations<N>, LmError>,
        mut observe: impl FnMut(LmTrial),
    ) -> Result<(LmStop, f64), LmError> {
        options.validate().map_err(LmError::Numerical)?;
        validate_scale(scale).map_err(LmError::Numerical)?;
        self.validate_selection(frames, N)
            .map_err(LmError::Window)?;
        let mut equations = evaluate(self)?;
        equations.validate_lm().map_err(LmError::Numerical)?;
        let mut damping = options.initial_damping;
        let mut singular_attempts = 0;
        let mut rejected = 0;
        let converged = |equations: &NormalEquations<N>| {
            options
                .gradient_tolerance
                .is_some_and(|tolerance| equations.gradient.iter().all(|g| g.abs() <= tolerance))
        };
        if converged(&equations) {
            return Ok((LmStop::Converged, equations.cost));
        }
        let initial_cost = equations.cost;
        for _ in 0..options.max_trials {
            let mut small_step = false;
            let mut solved = false;
            let trial = match equations.scaled_damped_step(scale, damping) {
                Ok(step) => {
                    singular_attempts = 0;
                    solved = true;
                    small_step = options
                        .step_tolerance
                        .is_some_and(|tolerance| step.0.iter().all(|d| d.abs() <= tolerance));
                    self.evaluate_lm_step(
                        frames,
                        &mut equations,
                        step,
                        &mut evaluate,
                        options,
                        damping,
                    )?
                }
                Err(VioError::SingularMatrix) => {
                    singular_attempts += 1;
                    options.trial(damping, None, None)
                }
                Err(error) => return Err(LmError::Numerical(error)),
            };
            observe(trial);
            damping = trial.next_damping;
            let negligible = trial.predicted_reduction.is_some_and(|predicted| {
                options
                    .cost_tolerance
                    .map_or(predicted <= 0.0, |tolerance| {
                        let floor = ROUND_OFF_COST_RATIO * initial_cost.max(1.0);
                        predicted <= tolerance * equations.cost
                            || (equations.cost <= floor && predicted <= floor)
                    })
            });
            if negligible && !trial.accepted {
                rejected += 1;
            } else if solved {
                rejected = 0;
            }
            if trial.accepted && converged(&equations) {
                return Ok((LmStop::Converged, equations.cost));
            }
            if trial.accepted && small_step {
                return Ok((LmStop::SmallStep, equations.cost));
            }
            let small_decrease = trial
                .actual_reduction
                .zip(options.cost_tolerance)
                .is_some_and(|(r, tolerance)| r <= tolerance * (equations.cost + r));
            // Damping alone can shorten a step; ask the undamped model before stopping.
            if trial.accepted
                && small_decrease
                && !options.cost_tolerance.is_some_and(|tolerance| {
                    undamped_prediction(&equations, scale)
                        .is_some_and(|predicted| predicted > tolerance * equations.cost)
                })
            {
                return Ok((LmStop::SmallDecrease, equations.cost));
            }
            if singular_attempts == 6 {
                return Ok((LmStop::SingularSystem, equations.cost));
            }
            if options.max_rejected == Some(rejected) {
                return Ok((LmStop::Stalled, equations.cost));
            }
        }
        Ok((LmStop::TrialLimit, equations.cost))
    }
}

/// Cost reduction the undamped step predicts. A singular Hessian is solved with
/// a damping of 1e-9 times its largest scaled diagonal entry instead.
fn undamped_prediction<const N: usize>(
    equations: &NormalEquations<N>,
    scale: &[f64; N],
) -> Option<f64> {
    let step = match equations.scaled_damped_step(scale, 0.0) {
        Err(VioError::SingularMatrix) => {
            let largest = (0..N)
                .map(|i| equations.hessian[i][i] * scale[i] * scale[i])
                .fold(0.0, f64::max);
            // A zero damping would repeat the solve that just failed.
            if largest > 0.0 {
                equations.scaled_damped_step(scale, 1e-9 * largest)
            } else {
                return None;
            }
        }
        step => step,
    };
    step.ok().map(|(_, predicted)| predicted)
}
