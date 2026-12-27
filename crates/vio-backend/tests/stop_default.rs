use vio_backend::{KeyframeWindow, LmOptions, LmStop, NavigationState, NormalEquations};
use vio_math::{Se3, Vec3};

fn state() -> NavigationState {
    NavigationState {
        pose: Se3::identity(),
        velocity: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    }
}

#[test]
fn default_options_give_up_early_at_the_exact_solution() {
    let mut window = KeyframeWindow::<1>::new();
    let frame = window.insert(state()).unwrap();
    let mut trials = 0;
    let stop = window
        .optimize_lm(
            &[frame],
            LmOptions::default(),
            |_| Ok(NormalEquations::<15>::default()),
            |_| trials += 1,
        )
        .unwrap();
    assert_ne!(stop, LmStop::TrialLimit);
    assert!(trials <= 6, "{trials} trials");
}
