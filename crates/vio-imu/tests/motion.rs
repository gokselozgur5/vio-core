use vio_imu::{MotionIntegrator, MotionSample};
use vio_math::Vec3;

fn vector(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

fn sample(timestamp_ns: i64, rate: [f64; 3], accel: [f64; 3]) -> MotionSample {
    MotionSample {
        timestamp_ns,
        angular_velocity: vector(rate),
        acceleration: vector(accel),
    }
}

fn assert_vector(actual: Vec3<f64>, expected: [f64; 3]) {
    for ([actual], expected) in actual.into_rows().into_iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }
}

#[test]
fn integrates_constant_acceleration_over_unequal_steps() {
    let acceleration = [2.0, -4.0, 8.0];
    let samples = [0, 125_000_000, 500_000_000, 1_250_000_000]
        .map(|time| sample(time, [0.0; 3], acceleration));
    let mut motion = MotionIntegrator::new(vector([0.0; 3]), vector([0.0; 3])).unwrap();
    motion.integrate(&samples).unwrap();

    assert_vector(motion.delta().velocity, [2.5, -5.0, 10.0]);
    assert_vector(motion.delta().position, [1.5625, -3.125, 6.25]);
}

#[test]
fn matches_noncommuting_rotations_across_split_windows() {
    let quarter = core::f64::consts::FRAC_PI_2;
    let samples = [
        sample(0, [quarter, 0.0, 0.0], [1.0, 0.0, 0.0]),
        sample(1_000_000_000, [0.0, quarter / 2.0, 0.0], [0.0, 0.0, 1.0]),
        sample(3_000_000_000, [0.0; 3], [0.0, 0.0, 1.0]),
        sample(3_500_000_000, [f64::NAN; 3], [f64::NAN; 3]),
    ];
    let mut whole = MotionIntegrator::new(vector([0.0; 3]), vector([0.0; 3])).unwrap();
    let mut split = whole.clone();
    whole.integrate(&samples).unwrap();
    split.integrate(&samples[..2]).unwrap();
    split.integrate(&samples[1..]).unwrap();

    // The start orientations map the three accelerations to +X, -Y, +X.
    let delta = whole.delta();
    assert_vector(delta.velocity, [1.5, -2.0, 0.0]);
    assert_vector(delta.position, [3.125, -3.0, 0.0]);
    for (axis, expected) in [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
    ] {
        assert_vector(delta.rotation.act(&vector(axis)).unwrap(), expected);
    }
    assert_eq!(split.delta(), delta);
}
