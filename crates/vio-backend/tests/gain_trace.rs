use vio_backend::{
    KeyframeWindow, LmError, LmOptions, LmStop, LmTrial, NavigationState, NormalEquations,
};
use vio_math::{Se3, Vec3, VioError};

/// Runs one trial on a unit quadratic in the first velocity axis with minimum at `target`.
/// A `sign` of -1 reverses the gradient, and 0 removes it.
fn one_trial(target: f64, sign: f64) -> LmTrial {
    let mut window = KeyframeWindow::<1>::new();
    let state = NavigationState {
        pose: Se3::identity(),
        velocity: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    };
    let frame = window.insert(state).unwrap();
    let options = LmOptions {
        max_trials: 1,
        ..LmOptions::default()
    };
    let mut trials = Vec::new();
    window
        .optimize_lm(
            &[frame],
            options,
            |window| {
                let error = window.get(frame).unwrap().velocity.into_rows()[0][0] - target;
                let mut equations = NormalEquations::<15> {
                    cost: 0.5 * error * error,
                    ..NormalEquations::default()
                };
                equations.gradient[6] = sign * error;
                for (i, row) in equations.hessian.iter_mut().enumerate() {
                    row[i] = 1.0;
                }
                Ok(equations)
            },
            |trial| trials.push(trial),
        )
        .unwrap();
    trials[0]
}

#[test]
fn accepted_and_rejected_trials_report_both_reductions() {
    for (sign, accepted) in [(1.0, true), (-1.0, false)] {
        let trial = one_trial(1.0, sign);
        let actual = trial.actual_reduction.unwrap();
        let predicted = trial.predicted_reduction.unwrap();
        assert_eq!(trial.accepted, accepted);
        assert_eq!(trial.damping, LmOptions::default().initial_damping);
        assert!(predicted > 0.0);
        assert_eq!(actual > 0.0, accepted);
        assert_eq!(trial.gain_ratio, Some(actual / predicted));
    }
}

#[test]
fn zero_prediction_is_exposed_without_a_ratio() {
    let trial = one_trial(1.0, 0.0);
    assert_eq!(trial.predicted_reduction, Some(0.0));
    assert_eq!(trial.actual_reduction, None);
    assert_eq!(trial.gain_ratio, None);
    assert!(!trial.accepted);
}

#[test]
fn invalid_projection_keeps_the_prediction_only() {
    let mut window = KeyframeWindow::<1>::new();
    let state = NavigationState {
        pose: Se3::identity(),
        velocity: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    };
    let frame = window.insert(state).unwrap();
    let options = LmOptions {
        max_trials: 1,
        ..LmOptions::default()
    };
    let (mut calls, mut trials) = (0, Vec::new());
    let stop = window.optimize_lm(
        &[frame],
        options,
        |_| {
            calls += 1;
            if calls > 1 {
                return Err(LmError::Numerical(VioError::InvalidProjection));
            }
            let mut equations = NormalEquations::<15> {
                cost: 0.5,
                ..NormalEquations::default()
            };
            equations.gradient[6] = -1.0;
            for (i, row) in equations.hessian.iter_mut().enumerate() {
                row[i] = 1.0;
            }
            Ok(equations)
        },
        |trial| trials.push(trial),
    );
    assert_eq!(stop, Ok(LmStop::TrialLimit));
    assert_eq!((calls, trials.len()), (2, 1));
    let trial = trials[0];
    assert!(trial.predicted_reduction.is_some_and(|p| p > 0.0));
    assert_eq!(trial.actual_reduction, None);
    assert_eq!(trial.gain_ratio, None);
    assert!(!trial.accepted);
    assert_eq!(trial.next_damping, 10.0 * trial.damping);
    assert_eq!(window.get(frame).unwrap(), &state);
}
