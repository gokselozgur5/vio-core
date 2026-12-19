#![forbid(unsafe_code)]

use vio_backend::{
    InertialFactor, InverseDepthLandmark, KeyframeWindow, LmError, LmOptions, NavigationState,
    NormalEquations, RobustLoss,
};
use vio_camera::Pinhole;
use vio_imu::{ImuNoise, MotionSample};
use vio_math::{Matrix, Se3, Vec3, VioError};

const GYRO_BIAS: [f64; 3] = [0.0, 0.0, 0.01];
const ACCELERATION: [[f64; 3]; 4] = [
    [1.0, 0.0, 0.0],
    [-1.0, 1.0, 0.0],
    [-1.0, -2.0, 0.0],
    [1.0, 1.0, 0.0],
];

fn vector(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

fn truth() -> [NavigationState; 5] {
    let mut position = [0.0; 3];
    let mut velocity = [0.0; 3];
    std::array::from_fn(|frame| {
        if frame > 0 {
            for (axis, acceleration) in ACCELERATION[frame - 1].into_iter().enumerate() {
                position[axis] += velocity[axis] + 0.5 * acceleration;
                velocity[axis] += acceleration;
            }
        }
        NavigationState {
            pose: Se3 {
                trans: vector(position),
                ..Se3::identity()
            },
            velocity: vector(velocity),
            gyro_bias: vector(GYRO_BIAS),
            accel_bias: Vec3::zeros(),
        }
    })
}

#[test]
fn reference_trajectory_returns_to_rest_at_the_origin() {
    let states = truth();
    assert_ne!(states[2].pose.trans, states[0].pose.trans);
    assert_eq!(states[4], states[0]);
}

const GRAVITY: f64 = 9.81;
const SECOND_NS: i64 = 1_000_000_000;

fn samples(interval: i64, [x, y, z]: [f64; 3]) -> [MotionSample<f64>; 3] {
    [0, SECOND_NS / 2, SECOND_NS].map(|offset| MotionSample {
        timestamp_ns: interval * SECOND_NS + offset,
        angular_velocity: vector(GYRO_BIAS),
        acceleration: vector([x, y, z + GRAVITY]),
    })
}

fn span(samples: &[MotionSample<f64>; 3]) -> [i64; 2] {
    [samples[0].timestamp_ns, samples[2].timestamp_ns]
}

fn inertial(samples: &[MotionSample<f64>; 3]) -> Result<InertialFactor, VioError> {
    InertialFactor::<f64>::from_samples(
        samples,
        vector(GYRO_BIAS),
        Vec3::zeros(),
        ImuNoise::<f64>::diagonal([1.0; 6])?,
        Matrix::identity(),
    )
}

#[test]
fn inertial_observations_match_the_reference_trajectory() -> Result<(), VioError> {
    let states = truth();
    for (i, acceleration) in ACCELERATION.into_iter().enumerate() {
        let imu = samples(i as i64, acceleration);
        let gravity = vector([0.0, 0.0, -GRAVITY]);
        let factor = inertial(&imu)?;
        let evaluate =
            |end: &NavigationState| factor.residual(&states[i], end, span(&imu), gravity);
        let residual = evaluate(&states[i + 1])?;
        let jacobian = inertial_columns(&states[i + 1], evaluate)?;
        let reference = inertial_reference(&imu)?;
        let mut maximum = 0.0_f64;
        for (row, entries) in jacobian.iter().enumerate() {
            let mut row_error = 0.0;
            for (column, &value) in entries.iter().enumerate() {
                let error = (value - reference[row][column]).abs();
                assert!(
                    error < 1e-6,
                    "interval {i}, inertial row {row}, column {column}: {error}"
                );
                row_error += error;
            }
            assert!(
                row_error < 1e-6,
                "interval {i}, inertial row {row}, sum of errors: {row_error}"
            );
            maximum = maximum.max(row_error);
        }
        println!("interval {i}, inertial Jacobian infinity-norm error {maximum:e}");
        for (row, value) in residual.into_iter().enumerate() {
            assert!(
                value.abs() < 1e-10,
                "interval {i}, inertial row {row}: {value}"
            );
        }
    }
    Ok(())
}

const STEP: f64 = 1e-7;

fn central<const ROWS: usize, const COLS: usize>(
    mut evaluate: impl FnMut(usize, f64) -> Result<[f64; ROWS], VioError>,
) -> Result<[[f64; COLS]; ROWS], VioError> {
    let mut jacobian = [[0.0; COLS]; ROWS];
    for column in 0..COLS {
        let plus = evaluate(column, STEP)?;
        let minus = evaluate(column, -STEP)?;
        for (row, (a, b)) in jacobian.iter_mut().zip(plus.into_iter().zip(minus)) {
            row[column] = (a - b) / (2.0 * STEP);
        }
    }
    Ok(jacobian)
}

fn inertial_columns(
    target: &NavigationState,
    residual: impl Fn(&NavigationState) -> Result<[f64; 15], VioError>,
) -> Result<[[f64; 15]; 15], VioError> {
    central(|column, shift| {
        let mut state = *target;
        let mut increment = [0.0; 15];
        increment[column] = shift;
        state.apply_increment(&increment)?;
        residual(&state)
    })
}

fn inertial_reference(imu: &[MotionSample<f64>; 3]) -> Result<[[f64; 15]; 15], VioError> {
    use vio_imu::MotionIntegrator;
    use vio_math::Cholesky;

    let noise = ImuNoise::<f64>::diagonal([1.0; 6])?;
    let mut motion =
        MotionIntegrator::<f64>::with_noise(imu[0].angular_velocity, Vec3::zeros(), noise)?;
    motion.integrate(imu)?;
    let lower = Cholesky::factor(&motion.covariance().matrix(), 0.0)?
        .lower()
        .into_rows();
    // At the identity-attitude solution, right target rotation, world
    // velocity, and right target translation map directly to the motion rows.
    let mut jacobian = [[0.0; 15]; 15];
    for (row, column) in (3..9).chain(0..3).chain(9..15).enumerate() {
        jacobian[row][column] = 1.0;
    }
    for (i, coefficients) in lower.iter().enumerate() {
        let (previous, current) = jacobian.split_at_mut(i);
        for (coefficient, solved) in coefficients.iter().zip(previous) {
            for (entry, solved) in current[0].iter_mut().zip(solved) {
                *entry -= coefficient * *solved;
            }
        }
        for entry in &mut current[0] {
            *entry /= coefficients[i];
        }
    }
    Ok(jacobian)
}

const POINTS: [[f64; 3]; 6] = [
    [0.4, 0.5, 2.0],
    [-0.3, 0.6, 3.0],
    [0.8, -0.5, 4.0],
    [-0.7, -0.4, 5.0],
    [0.1, 0.9, 3.5],
    [0.9, 0.2, 2.5],
];

fn track(
    point: [f64; 3],
    target: &NavigationState,
) -> Result<(InverseDepthLandmark, [f64; 2]), VioError> {
    let [x, y, z] = point;
    let [[tx], [ty], [tz]] = target.pose.trans.into_rows();
    // The reference camera is at the body origin and stays world-aligned.
    let pixel = [
        80.0 * (x - tx) / (z - tz) + 64.0,
        90.0 * (y - ty) / (z - tz) + 48.0,
    ];
    Ok((InverseDepthLandmark::new([x / z, y / z], 1.0 / z)?, pixel))
}

#[test]
fn reprojection_observations_match_the_reference_trajectory() -> Result<(), VioError> {
    let camera = Pinhole::<f64>::new(80.0, 90.0, 64.0, 48.0)?;
    let states = truth();
    let mut maximum = 0.0_f64;
    for (frame, target) in states.iter().enumerate().skip(1) {
        for (id, point) in POINTS.into_iter().enumerate() {
            let (landmark, pixel) = track(point, target)?;
            let host = states[0].pose;
            let block = landmark.linearize(&camera, &host, &target.pose, pixel)?;
            let [x, y, z] = point;
            let numerical = central::<2, 13>(|column, shift| {
                let mut poses = [host, target.pose];
                let mut depth = 1.0 / z;
                if column == 12 {
                    depth += shift;
                } else {
                    let mut delta = [[0.0]; 6];
                    delta[column % 6][0] = shift;
                    let pose = &mut poses[column / 6];
                    *pose = pose.compose(&Se3::exp(&Matrix::from_rows(delta))?)?;
                }
                InverseDepthLandmark::new([x / z, y / z], depth)?
                    .residual(&camera, &poses[0], &poses[1], pixel)
            })?;
            for (row, entries) in numerical.into_iter().enumerate() {
                let mut row_error = 0.0;
                let analytic = block.host.into_rows()[row]
                    .into_iter()
                    .chain(block.target.into_rows()[row])
                    .chain(block.inverse_depth.into_rows()[row]);
                for (column, (expected, actual)) in entries.into_iter().zip(analytic).enumerate() {
                    let error = (expected - actual).abs();
                    assert!(
                        error < 1e-6,
                        "frame {frame}, track {id}, row {row}, column {column}: {error}"
                    );
                    row_error += error;
                }
                assert!(
                    row_error < 1e-6,
                    "frame {frame}, track {id}, row {row}, sum of errors: {row_error}"
                );
                maximum = maximum.max(row_error);
            }
            assert!(
                block.residual.iter().all(|value| value.abs() < 1e-10),
                "frame {frame}, track {id}: {:?}",
                block.residual
            );
        }
    }
    println!("maximum reprojection Jacobian infinity-norm error {maximum:e}");
    Ok(())
}

fn stationary_seed() -> Result<([NavigationState; 5], Vec3<f64>), vio_backend::StationaryError> {
    let estimate = vio_backend::initialize_stationary(
        &samples(-1, [0.0; 3]),
        &vio_backend::StationaryThresholds {
            min_samples: 3,
            min_duration_ns: SECOND_NS,
            max_gap_ns: SECOND_NS / 2,
            gravity_magnitude: GRAVITY,
            gravity_tolerance: 0.01,
            max_accel_deviation: 0.01,
            max_gyro_deviation: 0.01,
            max_angular_speed: 0.02,
        },
    )?;
    let gravity = vector(
        estimate
            .gravity_direction
            .into_rows()
            .map(|[x]| x * GRAVITY),
    );
    let initial = NavigationState {
        pose: Se3::identity(),
        velocity: Vec3::zeros(),
        gyro_bias: estimate.gyro_bias,
        accel_bias: Vec3::zeros(),
    };
    Ok(([initial; 5], gravity))
}

#[test]
fn stationary_initialization_anchors_the_trajectory() -> Result<(), vio_backend::StationaryError> {
    let (initial, gravity) = stationary_seed()?;
    assert_eq!(initial[0], truth()[0]);
    assert_eq!(gravity, vector([0.0, 0.0, -GRAVITY]));
    Ok(())
}

fn dynamic_seed() -> Result<([NavigationState; 5], Vec3<f64>), vio_backend::DynamicError> {
    use vio_backend::{initialize_dynamic, DynamicInterval};
    use vio_imu::MotionDelta;
    use vio_math::So3;

    let intervals: [_; 4] = std::array::from_fn(|i| {
        let [x, y, z] = ACCELERATION[i];
        let force = [x, y, z + GRAVITY];
        DynamicInterval {
            span_ns: span(&samples(i as i64, ACCELERATION[i])),
            delta: MotionDelta {
                rotation: So3::identity(),
                velocity: vector(force),
                position: vector(force.map(|value| 0.5 * value)),
            },
        }
    });
    let mut states = truth();
    let positions = states.map(|state| vector(state.pose.trans.into_rows().map(|[x]| x / 2.0)));
    let mut velocities = [Vec3::zeros(); 5];
    let estimate = initialize_dynamic(&positions, &intervals, So3::identity(), &mut velocities)?;
    assert!(
        (estimate.scale - 2.0).abs() < 1e-10,
        "scale: {}",
        estimate.scale
    );
    for ((state, position), velocity) in states.iter_mut().zip(positions).zip(velocities) {
        state.pose.trans = vector(position.into_rows().map(|[x]| x * estimate.scale));
        state.velocity = velocity;
    }
    Ok((states, estimate.gravity))
}

#[test]
fn dynamic_initialization_recovers_metric_scale_and_gravity(
) -> Result<(), vio_backend::DynamicError> {
    let (_, gravity) = dynamic_seed()?;
    let [[x], [y], [z]] = gravity.into_rows();
    assert!(
        x.abs().max(y.abs()).max((z + GRAVITY).abs()) < 1e-10,
        "{gravity:?}"
    );
    Ok(())
}

const LOSS: RobustLoss = RobustLoss::Huber { scale: 100.0 };

fn update_interval(
    host: NavigationState,
    initial: NavigationState,
    imu: &[MotionSample<f64>; 3],
    gravity: Vec3<f64>,
    reference: &NavigationState,
    visible: [bool; POINTS.len()],
) -> Result<NavigationState, LmError> {
    let factor = inertial(imu).map_err(LmError::Numerical)?;
    let camera = Pinhole::<f64>::new(80.0, 90.0, 64.0, 48.0).map_err(LmError::Numerical)?;
    let mut window = KeyframeWindow::<2>::new();
    let fixed = window.insert(host).map_err(LmError::Window)?;
    let moving = window.insert(initial).map_err(LmError::Window)?;
    window.optimize_lm(
        &[moving],
        LmOptions::default(),
        |window| {
            let host = window.get(fixed).map_err(LmError::Window)?;
            let target = window.get(moving).map_err(LmError::Window)?;
            let residual = |end: &NavigationState| factor.residual(host, end, span(imu), gravity);
            let mut equations = NormalEquations::default();
            equations
                .add_block(
                    LOSS,
                    &residual(target).map_err(LmError::Numerical)?,
                    &inertial_columns(target, residual).map_err(LmError::Numerical)?,
                )
                .map_err(LmError::Numerical)?;
            for (point, keep) in POINTS.into_iter().zip(visible) {
                if !keep {
                    continue;
                }
                let (landmark, pixel) = track(point, reference).map_err(LmError::Numerical)?;
                let block = landmark
                    .linearize(&camera, &Se3::identity(), &target.pose, pixel)
                    .map_err(LmError::Numerical)?;
                let jacobian = block.target.into_rows().map(|pose| {
                    let mut row = [0.0; 15];
                    row[..6].copy_from_slice(&pose);
                    row
                });
                equations
                    .add_block(LOSS, &block.residual, &jacobian)
                    .map_err(LmError::Numerical)?;
            }
            Ok(equations)
        },
        |_| {},
    )?;
    window.get(moving).copied().map_err(LmError::Window)
}

#[test]
fn visual_inertial_window_updates_from_rest() -> Result<(), LmError> {
    let states = truth();
    let imu = samples(0, ACCELERATION[0]);
    let result = update_interval(
        states[0],
        states[0],
        &imu,
        vector([0.0, 0.0, -GRAVITY]),
        &states[1],
        [true; POINTS.len()],
    )?;
    assert!(position_error(result, states[1]) < 1e-8, "{result:?}");
    Ok(())
}

fn position_error(state: NavigationState, reference: NavigationState) -> f64 {
    distance(state.pose.trans, reference.pose.trans)
}

fn distance(a: Vec3<f64>, b: Vec3<f64>) -> f64 {
    a.into_rows()
        .into_iter()
        .zip(b.into_rows())
        .map(|([a], [b])| (a - b).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn replay(
    mode: &str,
    (mut states, gravity): ([NavigationState; 5], Vec3<f64>),
    visibility: [[bool; POINTS.len()]; 4],
) -> [NavigationState; 5] {
    let reference = truth();
    for (i, acceleration) in ACCELERATION.into_iter().enumerate() {
        let frame = i + 1;
        let mut initial = states[frame];
        let mut offset = [0.0; 15];
        offset[..6].copy_from_slice(&[0.08, -0.04, 0.06, 0.02, -0.03, 0.01]);
        initial
            .apply_increment(&offset)
            .expect("finite seed perturbation");
        let final_state = update_interval(
            states[i],
            initial,
            &samples(i as i64, acceleration),
            gravity,
            &reference[frame],
            visibility[i],
        )
        .unwrap_or_else(|error| panic!("{mode}, frame {frame}, window update: {error:?}"));
        let before = position_error(initial, reference[frame]);
        let after = position_error(final_state, reference[frame]);
        println!("{mode}, frame {frame}, position error {before:e} -> {after:e} m");
        assert!(
            after < 1e-7 && after < before * 1e-5,
            "{mode}, frame {frame}, position error {before:e} -> {after:e}"
        );
        let velocity_before = distance(initial.velocity, reference[frame].velocity);
        let velocity_after = distance(final_state.velocity, reference[frame].velocity);
        let attitude_before = distance(initial.pose.rot.log(), Vec3::zeros());
        let attitude_after = distance(final_state.pose.rot.log(), Vec3::zeros());
        println!(
            "{mode}, frame {frame}, velocity error {velocity_before:e} -> {velocity_after:e} m/s, \
             attitude error {attitude_before:e} -> {attitude_after:e} rad"
        );
        assert!(
            velocity_after < 1e-7,
            "{mode}, frame {frame}, velocity error {velocity_after:e}"
        );
        assert!(
            attitude_after < 1e-7 && attitude_after < attitude_before * 1e-5,
            "{mode}, frame {frame}, attitude error {attitude_before:e} -> {attitude_after:e}"
        );
        states[frame] = final_state;
    }
    states
}

#[test]
fn both_initializers_converge_on_the_closed_trajectory() {
    let stationary = stationary_seed().expect("stationary initialization");
    let dynamic = dynamic_seed().expect("dynamic initialization");
    let visible = [[true; POINTS.len()]; 4];
    replay("stationary", stationary, visible);
    replay("dynamic", dynamic, visible);
}

fn state_bits(state: NavigationState) -> impl Iterator<Item = u64> {
    state
        .pose
        .rot
        .matrix()
        .into_rows()
        .into_iter()
        .flatten()
        .chain(
            [
                state.pose.trans,
                state.velocity,
                state.gyro_bias,
                state.accel_bias,
            ]
            .into_iter()
            .flat_map(|vector| vector.into_rows().into_iter().flatten()),
        )
        .map(f64::to_bits)
}

#[test]
fn dropped_tracks_recover_with_bitwise_repeatability() {
    let mut visible = [[true; POINTS.len()]; 4];
    visible[1] = [true, false, true, false, true, false];
    visible[2] = [false; POINTS.len()];
    let stationary = stationary_seed().expect("stationary initialization");
    let dynamic = dynamic_seed().expect("dynamic initialization");
    for (mode, seed) in [
        ("stationary dropout", stationary),
        ("dynamic dropout", dynamic),
    ] {
        let baseline = replay(mode, seed, visible);
        for repeat in 1..=2 {
            println!("{mode}, repeat {repeat}");
            let actual = replay(mode, seed, visible);
            for (frame, (expected, actual)) in baseline.into_iter().zip(actual).enumerate() {
                for (component, (expected, actual)) in
                    state_bits(expected).zip(state_bits(actual)).enumerate()
                {
                    assert_eq!(
                        actual, expected,
                        "{mode}, repeat {repeat}, frame {frame}, state component {component}"
                    );
                }
            }
        }
    }
}
