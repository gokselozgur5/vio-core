use vio_backend::{
    FrameHandle, KeyframeWindow, LmError, LmOptions, NavigationState, NormalEquations,
};
use vio_math::{Se3, Vec3, VioError};

fn one_trial() -> LmOptions {
    LmOptions {
        initial_damping: 1.0,
        max_trials: 1,
        ..LmOptions::default()
    }
}

fn window() -> (KeyframeWindow<1>, FrameHandle) {
    let mut window = KeyframeWindow::new();
    let state = NavigationState {
        pose: Se3::identity(),
        velocity: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    };
    let frame = window.insert(state).unwrap();
    (window, frame)
}

fn velocity(window: &KeyframeWindow<1>, frame: FrameHandle) -> f64 {
    window.get(frame).unwrap().velocity.into_rows()[0][0]
}

/// Cost `0.5 * (1 - v)^2` in the x velocity, column 6.
fn evaluate(
    frame: FrameHandle,
) -> impl FnMut(&KeyframeWindow<1>) -> Result<NormalEquations<15>, LmError> {
    move |window| {
        let error = 1.0 - velocity(window, frame);
        let mut equations = NormalEquations {
            cost: 0.5 * error * error,
            ..NormalEquations::default()
        };
        equations.gradient[6] = -error;
        equations.hessian[6][6] = 1.0;
        Ok(equations)
    }
}

#[test]
fn scale_applies_to_the_damped_step() {
    let (mut window, frame) = window();
    let mut scale = [1.0; 15];
    scale[6] = 1000.0;
    let mut trials = Vec::new();
    window
        .optimize_lm_scaled_report(&[frame], &scale, one_trial(), evaluate(frame), |trial| {
            trials.push(trial)
        })
        .unwrap();

    assert_eq!(trials.len(), 1);
    assert!(trials[0].accepted);
    assert!((velocity(&window, frame) - 1e6 / 1_000_001.0).abs() < 1e-9);
}

#[test]
fn unit_scale_matches_the_unscaled_report() {
    let (mut scaled, frame) = window();
    let (mut plain, other) = window();
    let mut scaled_trials = Vec::new();
    let mut plain_trials = Vec::new();
    let scaled_report = scaled.optimize_lm_scaled_report(
        &[frame],
        &[1.0; 15],
        one_trial(),
        evaluate(frame),
        |trial| scaled_trials.push(trial),
    );
    let plain_report = plain.optimize_lm_report(&[other], one_trial(), evaluate(other), |trial| {
        plain_trials.push(trial)
    });

    assert_eq!(scaled_report, plain_report);
    assert_eq!(scaled_trials, plain_trials);
    assert_eq!(velocity(&scaled, frame), velocity(&plain, other));
}

#[test]
fn invalid_scale_is_refused_before_the_first_evaluation() {
    let options = LmOptions {
        max_trials: 0,
        ..LmOptions::default()
    };
    let cases: [(&[f64], VioError); 5] = [
        (&[0.0], VioError::InvalidParameter),
        (&[-1.0], VioError::InvalidParameter),
        (&[f64::NAN], VioError::NonFiniteInput),
        (&[f64::INFINITY], VioError::NonFiniteInput),
        (&[0.0, f64::NAN], VioError::NonFiniteInput),
    ];
    for (bad, expected) in cases {
        let (mut window, frame) = window();
        let mut scale = [1.0; 15];
        scale[3..3 + bad.len()].copy_from_slice(bad);
        let before = *window.get(frame).unwrap();
        let mut calls = 0;
        let mut inner = evaluate(frame);
        let result = window.optimize_lm_scaled_report(
            &[frame],
            &scale,
            options,
            |window| {
                calls += 1;
                inner(window)
            },
            |_| {},
        );

        assert_eq!(result, Err(LmError::Numerical(expected)), "{bad:?}");
        assert_eq!(calls, 0, "{bad:?}");
        assert_eq!(*window.get(frame).unwrap(), before, "{bad:?}");
    }
}
