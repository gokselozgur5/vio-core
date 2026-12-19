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
fn uphill_trials_preserve_both_frames_and_stop_at_the_bound() {
    let mut window = KeyframeWindow::<2>::new();
    let frames = [(); 2].map(|()| window.insert(state()).unwrap());
    let before = frames.map(|frame| *window.get(frame).unwrap());
    let mut trials = Vec::new();
    let stop = window
        .optimize_lm(
            &frames,
            LmOptions {
                max_trials: 3,
                ..LmOptions::default()
            },
            |window| {
                let mut equations = NormalEquations::<30>::default();
                for (i, frame) in frames.into_iter().enumerate() {
                    let velocity = window.get(frame).unwrap().velocity.into_rows()[0][0];
                    // Reverse the derivative to propose uphill steps.
                    equations.cost += 0.5 * (1.0 + velocity) * (1.0 + velocity);
                    let column = 15 * i + 6;
                    equations.gradient[column] = -(1.0 + velocity);
                    equations.hessian[column][column] = 1.0;
                }
                Ok(equations)
            },
            |trial| trials.push(trial),
        )
        .unwrap();

    assert_eq!(stop, LmStop::TrialLimit);
    assert_eq!(trials.len(), 3);
    for trial in trials {
        assert!(trial.gain_ratio.unwrap() < 0.0 && !trial.accepted);
        assert_eq!(trial.next_damping, 10.0 * trial.damping);
    }
    assert_eq!(frames.map(|frame| *window.get(frame).unwrap()), before);
}

const SPAN: [i64; 2] = [0, 1_000_000_000];
const LOSS: vio_backend::RobustLoss = vio_backend::RobustLoss::Huber { scale: 100.0 };

fn inertial_factor() -> vio_backend::InertialFactor {
    let samples = [SPAN[0], 500_000_000, SPAN[1]].map(|timestamp_ns| vio_imu::MotionSample {
        timestamp_ns,
        angular_velocity: Vec3::zeros(),
        acceleration: Vec3::zeros(),
    });
    vio_backend::InertialFactor::<f64>::from_samples(
        &samples,
        Vec3::zeros(),
        Vec3::zeros(),
        vio_imu::ImuNoise::<f64>::diagonal([1.0; 6]).unwrap(),
        vio_math::Matrix::identity(),
    )
    .unwrap()
}

fn inertial_equations(
    factor: &vio_backend::InertialFactor,
    host: &NavigationState,
    target: &NavigationState,
) -> NormalEquations<15> {
    let residual = |end: &NavigationState| factor.residual(host, end, SPAN, Vec3::zeros()).unwrap();
    let mut jacobian = [[0.0; 15]; 15];
    let step = 1e-5;
    for column in 0..15 {
        let [plus, minus] = [step, -step].map(|shift| {
            let mut changed = *target;
            let mut delta = [0.0; 15];
            delta[column] = shift;
            changed.apply_increment(&delta).unwrap();
            residual(&changed)
        });
        for (row, (a, b)) in jacobian.iter_mut().zip(plus.into_iter().zip(minus)) {
            row[column] = (a - b) / (2.0 * step);
        }
    }
    let mut equations = NormalEquations::default();
    equations
        .add_block(LOSS, &residual(target), &jacobian)
        .unwrap();
    equations
}

fn add_visual_equations(
    equations: &mut NormalEquations<15>,
    host: &NavigationState,
    target: &NavigationState,
    truth: &NavigationState,
) {
    let camera = vio_camera::Pinhole::<f64>::new(200.0, 220.0, 160.0, 120.0).unwrap();
    for (x, y, depth) in [
        (0.1, 0.2, 2.0),
        (-0.1, 0.3, 3.0),
        (0.2, -0.3, 4.0),
        (-0.2, -0.1, 5.0),
    ] {
        let landmark = vio_backend::InverseDepthLandmark::new([x, y], 1.0 / depth).unwrap();
        let point = Vec3::from_rows([[x * depth], [y * depth], [depth]]);
        let world_point = host.pose.act(&point).unwrap();
        let observed = camera
            .project(&truth.pose.inverse().unwrap().act(&world_point).unwrap())
            .unwrap();
        let block = landmark
            .linearize(&camera, &host.pose, &target.pose, observed)
            .unwrap();
        let jacobian = block.target.into_rows().map(|pose| {
            let mut row = [0.0; 15];
            row[..6].copy_from_slice(&pose);
            row
        });
        equations
            .add_block(LOSS, &block.residual, &jacobian)
            .unwrap();
    }
}

#[test]
fn reduces_cost_on_an_overdetermined_two_view_inertial_window() {
    let mut host = state();
    host.velocity = Vec3::from_rows([[0.3], [0.0], [0.0]]);
    let mut truth = host;
    truth.pose.trans = host.velocity;
    let mut initial = truth;
    let mut offset = [0.0; 15];
    offset[0] = 0.1;
    offset[4] = -0.05;
    offset[8] = 0.1;
    offset[10] = 0.02;
    initial.apply_increment(&offset).unwrap();

    let mut window = KeyframeWindow::<2>::new();
    let anchor = window.insert(host).unwrap();
    let moving = window.insert(initial).unwrap();
    let factor = inertial_factor();
    let evaluate = |window: &KeyframeWindow<2>| {
        let host = window.get(anchor).unwrap();
        let target = window.get(moving).unwrap();
        let mut equations = inertial_equations(&factor, host, target);
        add_visual_equations(&mut equations, host, target, &truth);
        Ok(equations)
    };
    let initial_cost = evaluate(&window).unwrap().cost;
    let mut trials = Vec::new();
    window
        .optimize_lm(&[moving], LmOptions::default(), evaluate, |trial| {
            trials.push(trial)
        })
        .unwrap();

    assert!(initial_cost > 0.0);
    assert!(evaluate(&window).unwrap().cost < initial_cost * 1e-6);
    assert_eq!(window.get(anchor), Ok(&host));
    assert!(trials[0].accepted);
    for trial in trials {
        if trial.accepted {
            assert!(trial.gain_ratio.unwrap() > LmOptions::default().min_gain_ratio);
            assert!(trial.next_damping < trial.damping);
        }
    }
}

#[test]
fn zero_prediction_skips_candidate_evaluation() {
    let mut window = KeyframeWindow::<1>::new();
    let frame = window.insert(state()).unwrap();
    let mut evaluations = 0;
    let mut trials = Vec::new();
    let stop = window
        .optimize_lm(
            &[frame],
            LmOptions {
                max_trials: 2,
                ..LmOptions::default()
            },
            |_| {
                evaluations += 1;
                Ok(NormalEquations::<15>::default())
            },
            |trial| trials.push(trial),
        )
        .unwrap();
    assert_eq!(stop, LmStop::TrialLimit);
    assert_eq!(evaluations, 1);
    assert_eq!(trials.len(), 2);
    assert!(trials
        .iter()
        .all(|trial| trial.gain_ratio.is_none() && !trial.accepted));
    assert_eq!(window.get(frame), Ok(&state()));
}

#[test]
fn nonfinite_normal_equations_return_a_typed_error() {
    use vio_backend::LmError;
    use vio_math::VioError;

    let mut window = KeyframeWindow::<1>::new();
    let frame = window.insert(state()).unwrap();
    let result = window.optimize_lm(
        &[frame],
        LmOptions::default(),
        |_| {
            Ok(NormalEquations::<15> {
                cost: f64::NAN,
                ..NormalEquations::default()
            })
        },
        |_| panic!("An invalid initial model cannot produce a trial"),
    );
    assert_eq!(result, Err(LmError::Numerical(VioError::NonFiniteInput)));
}

#[test]
fn singular_system_stops_after_five_damping_retries() {
    let mut window = KeyframeWindow::<1>::new();
    let frame = window.insert(state()).unwrap();
    let options = LmOptions {
        initial_damping: 1.0,
        ..LmOptions::default()
    };
    let mut trials = Vec::new();
    let stop = window
        .optimize_lm(
            &[frame],
            options,
            |_| {
                let mut equations = NormalEquations::<15>::default();
                equations.hessian[0][0] = -1e6;
                Ok(equations)
            },
            |trial| trials.push(trial),
        )
        .unwrap();

    assert_eq!(stop, LmStop::SingularSystem);
    assert_eq!(trials.len(), 6);
    for (trial, damping) in trials.iter().zip([1.0, 10.0, 100.0, 1e3, 1e4, 1e5]) {
        assert_eq!(trial.damping, damping);
        assert_eq!(trial.next_damping, 10.0 * damping);
        assert_eq!(trial.gain_ratio, None);
        assert!(!trial.accepted);
    }
    assert_eq!(window.get(frame), Ok(&state()));
}
