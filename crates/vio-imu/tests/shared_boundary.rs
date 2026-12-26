use vio_imu::{ImuNoise, MotionDelta, MotionIntegrator, MotionSample};
use vio_math::{Matrix, Vec3, VioError};

fn vector(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

fn sample(timestamp_ns: i64, rate: [f64; 3], accel: f64) -> MotionSample {
    MotionSample {
        timestamp_ns,
        angular_velocity: vector(rate),
        acceleration: vector([0.0, 0.0, accel]),
    }
}

/// Returns `a`, `b`, `c` and `b2`, which is `b` with another acceleration.
fn samples() -> [MotionSample; 4] {
    let rate = [0.0, 0.0, 0.1];
    [
        (0, 1.0),
        (10_000_000, 1.0),
        (20_000_000, 1.0),
        (10_000_000, 2.0),
    ]
    .map(|(time, accel)| sample(time, rate, accel))
}

fn start() -> MotionIntegrator {
    MotionIntegrator::new(vector([0.0; 3]), vector([0.0; 3])).unwrap()
}

type State = (MotionDelta, Matrix<f64, 9, 9>, [Matrix<f64, 3, 3>; 5]);

fn state(motion: &MotionIntegrator) -> State {
    let jacobians = [
        motion.rotation_gyro_bias_jacobian(),
        motion.velocity_gyro_bias_jacobian(),
        motion.velocity_accel_bias_jacobian(),
        motion.position_gyro_bias_jacobian(),
        motion.position_accel_bias_jacobian(),
    ];
    (motion.delta(), motion.covariance().matrix(), jacobians)
}

fn assert_rejected(mut motion: MotionIntegrator, boundary: MotionSample) {
    let [a, b, c, _] = samples();
    motion.integrate(&[a, b]).unwrap();
    let before = state(&motion);
    let result = motion.integrate(&[boundary, c]);
    assert_eq!(result, Err(VioError::InvalidParameter));
    assert_eq!(state(&motion), before);
}

#[test]
fn rejects_a_different_acceleration_at_the_shared_timestamp() {
    assert_rejected(start(), samples()[3]);
}

#[test]
fn rejects_a_different_angular_velocity_alone() {
    let mut boundary = samples()[1];
    boundary.angular_velocity = vector([0.0, 0.0, 0.2]);
    assert_rejected(start(), boundary);
}

#[test]
fn a_rejected_call_still_accepts_the_stored_sample() {
    let [a, b, c, b2] = samples();
    let mut split = start();
    let mut whole = split.clone();
    split.integrate(&[a, b]).unwrap();
    split.integrate(&[b2, c]).unwrap_err();
    split.integrate(&[b, c]).unwrap();
    whole.integrate(&[a, b, c]).unwrap();
    assert_eq!(split.delta(), whole.delta());
}

#[test]
fn reset_forgets_the_boundary_sample() {
    let [a, b, c, b2] = samples();
    let mut motion = start();
    motion.integrate(&[a, b]).unwrap();
    motion.reset();
    assert_eq!(motion.integrate(&[b2, c]), Ok(()));
}

#[test]
fn rejection_leaves_a_propagated_covariance_unchanged() {
    let zero = vector([0.0; 3]);
    let noise = ImuNoise::diagonal([1e-4; 6]).unwrap();
    let motion = MotionIntegrator::with_noise(zero, zero, noise).unwrap();
    assert_rejected(motion, samples()[3]);
}

#[test]
fn a_non_finite_sample_is_a_mismatch_only_on_a_continued_call() {
    let [_, b, c, _] = samples();
    let mut boundary = b;
    boundary.angular_velocity = vector([f64::NAN, 0.0, 0.1]);
    assert_rejected(start(), boundary);
    let fresh = start().integrate(&[boundary, c]);
    assert_eq!(fresh, Err(VioError::NonFiniteInput));
}

#[test]
fn a_failed_call_does_not_move_the_boundary() {
    let [a, b, c, b2] = samples();
    let nan = sample(15_000_000, [0.0, 0.0, 0.1], f64::NAN);
    let mut motion = start();
    motion.integrate(&[a, b]).unwrap();
    let failed = motion.integrate(&[b, nan, c]);
    assert_eq!(failed, Err(VioError::NonFiniteInput));
    let moved = motion.integrate(&[b2, c]);
    assert_eq!(moved, Err(VioError::InvalidParameter));
    assert_eq!(motion.integrate(&[b, c]), Ok(()));
}

#[test]
fn signed_zero_is_the_same_measurement() {
    let [a, b, c, _] = samples();
    let mut boundary = b;
    boundary.angular_velocity = vector([-0.0, 0.0, 0.1]);
    let mut motion = start();
    motion.integrate(&[a, b]).unwrap();
    assert_eq!(motion.integrate(&[boundary, c]), Ok(()));
}

#[test]
fn rejects_a_different_single_precision_sample() {
    let zero = Vec3::from_rows([[0.0_f32]; 3]);
    let sample = |timestamp_ns, accel: f32| MotionSample {
        timestamp_ns,
        angular_velocity: zero,
        acceleration: Vec3::from_rows([[0.0], [0.0], [accel]]),
    };
    let mut motion = MotionIntegrator::new(zero, zero).unwrap();
    let first = [sample(0, 1.0), sample(10_000_000, 1.0)];
    motion.integrate(&first).unwrap();
    let next = [sample(10_000_000, 2.0), sample(20_000_000, 1.0)];
    assert_eq!(motion.integrate(&next), Err(VioError::InvalidParameter));
}
