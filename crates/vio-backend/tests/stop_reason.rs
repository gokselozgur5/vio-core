use vio_backend::{
    FrameHandle, KeyframeWindow, LmError, LmOptions, LmStop, NavigationState, NormalEquations,
};
use vio_math::{Se3, Vec3, VioError};

fn state() -> NavigationState {
    NavigationState {
        pose: Se3::identity(),
        velocity: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    }
}

#[test]
fn invalid_tolerances_are_rejected_before_evaluation() {
    let mut window = KeyframeWindow::<1>::new();
    let frame = window.insert(state()).unwrap();
    for (value, error) in [
        (-1.0, VioError::InvalidParameter),
        (f64::NAN, VioError::NonFiniteInput),
        (f64::INFINITY, VioError::NonFiniteInput),
    ] {
        let gradient = LmOptions {
            gradient_tolerance: Some(value),
            ..LmOptions::default()
        };
        let step = LmOptions {
            step_tolerance: Some(value),
            ..LmOptions::default()
        };
        for options in [gradient, step] {
            let result = window.optimize_lm::<15>(
                &[frame],
                options,
                |_| panic!("Invalid options cannot reach the evaluator"),
                |_| {},
            );
            assert_eq!(result, Err(LmError::Numerical(error)));
        }
    }
}

/// Quadratic in the first velocity axis with identity Hessian and minimum at `target`.
/// A negative `sign` reverses the gradient, so every proposed step goes uphill.
fn quadratic(
    window: &KeyframeWindow<1>,
    frame: FrameHandle,
    target: f64,
    sign: f64,
) -> NormalEquations<15> {
    let error = window.get(frame).unwrap().velocity.into_rows()[0][0] - target;
    let mut equations = NormalEquations {
        cost: 0.5 * error * error,
        ..NormalEquations::default()
    };
    equations.gradient[6] = sign * error;
    for (i, row) in equations.hessian.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    equations
}

#[test]
fn rejected_tiny_step_reports_the_trial_limit_and_initial_cost() {
    let mut window = KeyframeWindow::<1>::new();
    let frame = window.insert(state()).unwrap();
    let options = LmOptions {
        max_trials: 1,
        gradient_tolerance: Some(1e-9),
        step_tolerance: Some(1e-6),
        ..LmOptions::default()
    };
    let mut trials = Vec::new();
    let report = window.optimize_lm_report(
        &[frame],
        options,
        |window| Ok(quadratic(window, frame, 1e-8, -1.0)),
        |trial| trials.push(trial),
    );
    let initial_cost = 0.5 * 1e-8 * 1e-8;
    assert_eq!(report, Ok((LmStop::TrialLimit, initial_cost)));
    assert_eq!(trials.len(), 1);
    assert!(!trials[0].accepted);
    assert_eq!(window.get(frame), Ok(&state()));
}

#[test]
fn solved_initial_state_converges_without_trials() {
    let mut window = KeyframeWindow::<1>::new();
    let frame = window.insert(state()).unwrap();
    let options = LmOptions {
        max_trials: 20,
        gradient_tolerance: Some(1e-9),
        ..LmOptions::default()
    };
    let report = window.optimize_lm_report(
        &[frame],
        options,
        |window| {
            let mut equations = quadratic(window, frame, 0.0, 1.0);
            equations.cost = 0.25;
            Ok(equations)
        },
        |_| panic!("A solved state cannot produce a trial"),
    );
    assert_eq!(report, Ok((LmStop::Converged, 0.25)));
}

#[test]
fn gradient_reaching_tolerance_on_the_last_trial_converges() {
    let mut window = KeyframeWindow::<1>::new();
    let frame = window.insert(state()).unwrap();
    let options = LmOptions {
        max_trials: 1,
        gradient_tolerance: Some(1e-2),
        ..LmOptions::default()
    };
    let report = window.optimize_lm_report(
        &[frame],
        options,
        |window| Ok(quadratic(window, frame, 1.0, 1.0)),
        |trial| assert!(trial.accepted),
    );
    let (stop, cost) = report.unwrap();
    assert_eq!(stop, LmStop::Converged);
    assert_eq!(cost, quadratic(&window, frame, 1.0, 1.0).cost);
    assert!(cost < 1e-4);
}

#[test]
fn tiny_accepted_step_reports_small_step_and_accepted_cost() {
    let mut window = KeyframeWindow::<1>::new();
    let frame = window.insert(state()).unwrap();
    let options = LmOptions {
        step_tolerance: Some(1e-6),
        ..LmOptions::default()
    };
    let mut trials = Vec::new();
    let report = window.optimize_lm_report(
        &[frame],
        options,
        |window| Ok(quadratic(window, frame, 1e-8, 1.0)),
        |trial| trials.push(trial),
    );
    let (stop, cost) = report.unwrap();
    assert_eq!(stop, LmStop::SmallStep);
    assert_eq!(trials.len(), 1);
    assert!(trials[0].accepted);
    assert_eq!(cost, quadratic(&window, frame, 1e-8, 1.0).cost);
    assert!(cost < 0.5 * 1e-8 * 1e-8);
}
