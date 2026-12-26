use vio_backend::{KeyframeWindow, LmError, LmOptions, NavigationState};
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
