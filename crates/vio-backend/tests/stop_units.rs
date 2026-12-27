use vio_backend::{
    FrameHandle, KeyframeWindow, LmOptions, LmStop, LmTrial, NavigationState, NormalEquations,
};
use vio_math::{Se3, Vec3};

/// First gyro bias column and first accelerometer bias column.
const BIAS_COLUMNS: [usize; 2] = [9, 12];
const BIAS_ERROR: f64 = 1e-4;

/// Quadratic in the bias axis at `column` with identity Hessian and minimum at `-BIAS_ERROR`.
/// Every other gradient entry is zero.
fn bias_quadratic(
    window: &KeyframeWindow<1>,
    frame: FrameHandle,
    column: usize,
) -> NormalEquations<15> {
    let state = window.get(frame).unwrap();
    let bias = match column {
        9 => state.gyro_bias,
        12 => state.accel_bias,
        _ => panic!("column {column} is not a first bias axis"),
    };
    let error = bias.into_rows()[0][0] + BIAS_ERROR;
    let mut equations = NormalEquations {
        cost: 0.5 * error * error,
        ..NormalEquations::default()
    };
    equations.gradient[column] = error;
    for (i, row) in equations.hessian.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    equations
}

/// Returns the stop reason, the observed trials and the final bias gradient entry.
fn solve(column: usize, options: LmOptions) -> (LmStop, Vec<LmTrial>, f64) {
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
            |window| Ok(bias_quadratic(window, frame, column)),
            |trial| trials.push(trial),
        )
        .unwrap();
    let gradient = bias_quadratic(&window, frame, column).gradient[column];
    (stop, trials, gradient)
}

#[test]
fn tolerance_above_the_bias_entry_converges_while_the_bias_is_unsettled() {
    for column in BIAS_COLUMNS {
        let (stop, trials, gradient) = solve(
            column,
            LmOptions {
                gradient_tolerance: Some(1e-3),
                ..LmOptions::default()
            },
        );
        assert_eq!(stop, LmStop::Converged, "column {column}");
        assert!(trials.is_empty(), "column {column}");
        assert_eq!(gradient, BIAS_ERROR, "column {column}");
    }
}

#[test]
fn tolerance_below_the_bias_entry_converges_only_after_the_bias_moves() {
    for column in BIAS_COLUMNS {
        let (stop, trials, gradient) = solve(
            column,
            LmOptions {
                gradient_tolerance: Some(1e-5),
                ..LmOptions::default()
            },
        );
        assert!(!trials.is_empty(), "column {column}");
        assert_eq!(stop, LmStop::Converged, "column {column}");
        assert!(gradient.abs() <= 1e-5, "column {column}");
    }
}

/// One trial on the bias quadratic with only the step tolerance armed.
fn solve_one_step(column: usize, step_tolerance: f64) -> (LmStop, Vec<LmTrial>) {
    let options = LmOptions {
        gradient_tolerance: None,
        step_tolerance: Some(step_tolerance),
        max_trials: 1,
        ..LmOptions::default()
    };
    let (stop, trials, _) = solve(column, options);
    (stop, trials)
}

#[test]
fn step_tolerance_below_a_bias_only_step_does_not_stop_on_it() {
    for column in BIAS_COLUMNS {
        let (stop, trials) = solve_one_step(column, 1e-5);
        assert_eq!(stop, LmStop::TrialLimit, "column {column}");
        assert_eq!(trials.len(), 1, "column {column}");
        assert!(trials[0].accepted, "column {column}");
    }
}

#[test]
fn step_tolerance_above_a_bias_only_step_stops_after_it() {
    for column in BIAS_COLUMNS {
        let (stop, trials) = solve_one_step(column, 1e-3);
        assert_eq!(stop, LmStop::SmallStep, "column {column}");
        assert_eq!(trials.len(), 1, "column {column}");
        assert!(trials[0].accepted, "column {column}");
    }
}
