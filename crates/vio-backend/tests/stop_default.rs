use vio_backend::{KeyframeWindow, LmError, LmOptions, LmStop, NavigationState, NormalEquations};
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
    assert_eq!(stop, LmStop::Stalled);
    assert_eq!(trials, 5);
}

/// Target pose seen through four landmarks with inconsistent pixels, so the
/// cost at the optimum is not zero. The other state columns are held by a unit
/// diagonal.
fn reprojection(target: &NavigationState) -> Result<NormalEquations<15>, LmError> {
    noisy_reprojection(target, 1.0)
}

fn noisy_reprojection(
    target: &NavigationState,
    noise_factor: f64,
) -> Result<NormalEquations<15>, LmError> {
    let camera = vio_camera::Pinhole::<f64>::new(200.0, 220.0, 160.0, 120.0).unwrap();
    let loss = vio_backend::RobustLoss::Huber { scale: 100.0 };
    let mut equations = NormalEquations::<15>::default();
    for (x, y, depth, noise) in [
        (0.1, 0.2, 2.0, 0.5),
        (-0.1, 0.3, 3.0, -0.4),
        (0.2, -0.3, 4.0, 0.3),
        (-0.2, -0.1, 5.0, -0.6),
    ] {
        let landmark = vio_backend::InverseDepthLandmark::new([x, y], 1.0 / depth).unwrap();
        let noise = noise_factor * noise;
        let observed = [200.0 * x + 160.0 + noise, 220.0 * y + 120.0 - noise];
        let block = landmark
            .linearize(&camera, &Se3::identity(), &target.pose, observed)
            .map_err(LmError::Numerical)?;
        let jacobian = block.target.into_rows().map(|pose| {
            let mut row = [0.0; 15];
            row[..6].copy_from_slice(&pose);
            row
        });
        equations
            .add_block(loss, &block.residual, &jacobian)
            .unwrap();
    }
    for (column, row) in equations.hessian.iter_mut().enumerate().skip(6) {
        row[column] = 1.0;
    }
    Ok(equations)
}

fn solve(options: LmOptions) -> (LmStop, usize, f64) {
    let mut offset = [0.0; 15];
    offset[0] = 0.1;
    offset[4] = -0.05;
    solve_from(options, offset)
}

fn solve_from(options: LmOptions, offset: [f64; 15]) -> (LmStop, usize, f64) {
    solve_noisy(options, offset, 1.0)
}

fn solve_noisy(options: LmOptions, offset: [f64; 15], noise: f64) -> (LmStop, usize, f64) {
    let mut initial = state();
    initial.apply_increment(&offset).unwrap();
    let mut window = KeyframeWindow::<1>::new();
    let frame = window.insert(initial).unwrap();
    let mut trials = 0;
    let (stop, cost) = window
        .optimize_lm_report(
            &[frame],
            options,
            |window| noisy_reprojection(window.get(frame).unwrap(), noise),
            |_| trials += 1,
        )
        .unwrap();
    (stop, trials, cost)
}

fn disabled() -> LmOptions {
    LmOptions {
        cost_tolerance: None,
        max_rejected: None,
        ..LmOptions::default()
    }
}

#[test]
fn default_options_reach_the_same_cost_in_fewer_trials() {
    let (stop, trials, cost) = solve(LmOptions::default());
    let (full_stop, full_trials, full_cost) = solve(disabled());
    assert_eq!(full_stop, LmStop::TrialLimit);
    assert_eq!(full_trials, LmOptions::default().max_trials);
    assert_eq!(stop, LmStop::SmallDecrease);
    assert!(trials < full_trials, "{trials} trials");
    assert!(full_cost > 0.0);
    assert!((cost - full_cost).abs() <= 1e-6 * full_cost);
}

#[test]
fn default_options_do_not_give_up_far_from_the_solution() {
    let mut offset = [0.0; 15];
    offset[3] = 1.0;
    let (stop, _, cost) = solve_from(LmOptions::default(), offset);
    let (_, _, full_cost) = solve_from(disabled(), offset);
    assert_eq!(stop, LmStop::SmallDecrease);
    assert!((cost - full_cost).abs() <= 1e-6 * full_cost);
}

#[test]
fn unusable_stop_limits_are_refused() {
    for options in [
        LmOptions {
            max_rejected: Some(0),
            ..LmOptions::default()
        },
        LmOptions {
            cost_tolerance: Some(-1.0),
            ..LmOptions::default()
        },
        LmOptions {
            cost_tolerance: Some(f64::NAN),
            ..LmOptions::default()
        },
    ] {
        assert!(matches!(solve_result(options), Err(LmError::Numerical(_))));
    }
}

fn solve_result(options: LmOptions) -> Result<LmStop, LmError> {
    let mut window = KeyframeWindow::<1>::new();
    let frame = window.insert(state()).unwrap();
    window.optimize_lm(&[frame], options, |_| reprojection(&state()), |_| {})
}

#[test]
fn large_initial_damping_does_not_look_like_a_small_decrease() {
    let mut initial = state();
    initial.velocity = Vec3::from_rows([[1.0], [0.0], [0.0]]);
    let mut window = KeyframeWindow::<1>::new();
    let frame = window.insert(initial).unwrap();
    let options = LmOptions {
        initial_damping: 1e8,
        ..LmOptions::default()
    };
    let evaluate = |window: &KeyframeWindow<1>| {
        let x = window.get(frame).unwrap().velocity.into_rows()[0][0];
        let mut equations = NormalEquations::<15> {
            cost: 0.5 * x * x,
            ..NormalEquations::default()
        };
        equations.gradient[6] = x;
        for (column, row) in equations.hessian.iter_mut().enumerate() {
            row[column] = 1.0;
        }
        Ok(equations)
    };
    let (stop, cost) = window
        .optimize_lm_report(&[frame], options, evaluate, |_| {})
        .unwrap();
    assert!(cost < 1e-4, "{stop:?} at cost {cost}");
}

#[test]
fn default_options_stall_at_round_off_cost() {
    let mut offset = [0.0; 15];
    offset[2] = 0.3;
    let (stop, trials, cost) = solve_noisy(LmOptions::default(), offset, 0.0);
    let (_, _, full_cost) = solve_noisy(disabled(), offset, 0.0);
    assert_eq!(stop, LmStop::Stalled, "{trials} trials at cost {cost}");
    assert_eq!(cost, full_cost);
}

#[test]
fn default_options_stall_at_round_off_cost_from_a_close_start() {
    let mut offset = [0.0; 15];
    offset[1] = 1e-5;
    let options = LmOptions::default();
    let (stop, trials, cost) = solve_noisy(options, offset, 0.0);
    assert_eq!(stop, LmStop::Stalled, "{trials} trials at cost {cost}");
    assert!(trials < options.max_trials, "{trials} trials");
    assert!(cost <= 1e-24, "cost {cost}");
}

#[test]
fn large_first_cost_does_not_make_rejected_trials_negligible() {
    let x1 = 1.0 / 1.001;
    let mut window = KeyframeWindow::<1>::new();
    let frame = window.insert(state()).unwrap();
    let evaluate = |window: &KeyframeWindow<1>| {
        let x = window.get(frame).unwrap().velocity.into_rows()[0][0];
        let cost = if x == 0.0 {
            1e20
        } else if (x - x1).abs() < 1e-4 {
            1.0 - (x - x1)
        } else {
            2.0
        };
        let mut equations = NormalEquations::<15> {
            cost,
            ..NormalEquations::default()
        };
        equations.gradient[6] = -1.0;
        for (column, row) in equations.hessian.iter_mut().enumerate() {
            row[column] = 1.0;
        }
        Ok(equations)
    };
    let (stop, cost) = window
        .optimize_lm_report(&[frame], LmOptions::default(), evaluate, |_| {})
        .unwrap();
    assert!(cost < 1.0, "{stop:?} at cost {cost}");
}

#[test]
fn singular_hessian_does_not_look_like_a_small_decrease() {
    let mut initial = state();
    initial.velocity = Vec3::from_rows([[1.0], [0.0], [0.0]]);
    let mut window = KeyframeWindow::<1>::new();
    let frame = window.insert(initial).unwrap();
    let options = LmOptions {
        initial_damping: 1e8,
        ..LmOptions::default()
    };
    let evaluate = |window: &KeyframeWindow<1>| {
        let x = window.get(frame).unwrap().velocity.into_rows()[0][0];
        let mut equations = NormalEquations::<15> {
            cost: 0.5 * x * x,
            ..NormalEquations::default()
        };
        equations.gradient[6] = x;
        equations.hessian[6][6] = 1.0;
        Ok(equations)
    };
    let (stop, cost) = window
        .optimize_lm_report(&[frame], options, evaluate, |_| {})
        .unwrap();
    assert!(cost < 1e-4, "{stop:?} at cost {cost}");
}
