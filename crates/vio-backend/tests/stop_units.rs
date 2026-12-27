use vio_backend::{
    FrameHandle, KeyframeWindow, LmOptions, LmStop, LmTrial, NavigationState, NormalEquations,
};
use vio_math::{Se3, Vec3};

const BIAS_COLUMN: usize = 9;
const BIAS_ERROR: f64 = 1e-4;

/// Quadratic in the first gyro bias axis with identity Hessian and minimum at `-BIAS_ERROR`.
/// Every other gradient entry is zero.
fn bias_quadratic(window: &KeyframeWindow<1>, frame: FrameHandle) -> NormalEquations<15> {
    let error = window.get(frame).unwrap().gyro_bias.into_rows()[0][0] + BIAS_ERROR;
    let mut equations = NormalEquations {
        cost: 0.5 * error * error,
        ..NormalEquations::default()
    };
    equations.gradient[BIAS_COLUMN] = error;
    for (i, row) in equations.hessian.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    equations
}

/// Returns the stop reason, the observed trials and the final bias gradient entry.
fn solve(options: LmOptions) -> (LmStop, Vec<LmTrial>, f64) {
    let mut window = KeyframeWindow::<1>::new();
    let frame = window
        .insert(NavigationState {
            pose: Se3::identity(),
            velocity: Vec3::zeros(),
            gyro_bias: Vec3::zeros(),
            accel_bias: Vec3::zeros(),
        })
        .unwrap();
    let mut trials = Vec::new();
    let stop = window
        .optimize_lm::<15>(
            &[frame],
            options,
            |window| Ok(bias_quadratic(window, frame)),
            |trial| trials.push(trial),
        )
        .unwrap();
    let gradient = bias_quadratic(&window, frame).gradient[BIAS_COLUMN];
    (stop, trials, gradient)
}

#[test]
fn tolerance_above_the_bias_entry_converges_while_the_bias_is_unsettled() {
    let (stop, trials, gradient) = solve(LmOptions {
        gradient_tolerance: Some(1e-3),
        ..LmOptions::default()
    });
    assert_eq!(stop, LmStop::Converged);
    assert!(trials.is_empty());
    assert_eq!(gradient, BIAS_ERROR);
}

#[test]
fn tolerance_below_the_bias_entry_converges_only_after_the_bias_moves() {
    let (stop, trials, gradient) = solve(LmOptions {
        gradient_tolerance: Some(1e-5),
        ..LmOptions::default()
    });
    assert!(!trials.is_empty());
    assert_eq!(stop, LmStop::Converged);
    assert!(gradient.abs() <= 1e-5);
}
