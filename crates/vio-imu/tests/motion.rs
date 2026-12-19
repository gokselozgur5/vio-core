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

#[test]
fn keyframe_reset_preserves_both_biases_in_single_precision() {
    let gyro_bias = Vec3::from_rows([[0.0_f32], [0.0], [1.0]]);
    let accel_bias = Vec3::from_rows([[1.0_f32], [0.0], [0.0]]);
    let mut motion = MotionIntegrator::new(gyro_bias, accel_bias).unwrap();
    let origin = i64::MAX - 1_000_000_000;
    let sample = MotionSample {
        timestamp_ns: origin,
        angular_velocity: gyro_bias,
        acceleration: Vec3::from_rows([[3.0], [0.0], [0.0]]),
    };

    for end in [origin + 500_000_000, i64::MAX] {
        let dt = (end - origin) as f32 / 1_000_000_000.0;
        motion
            .integrate(&[
                sample,
                MotionSample {
                    timestamp_ns: end,
                    ..sample
                },
            ])
            .unwrap();
        let delta = motion.delta();
        assert_eq!(delta.rotation, vio_math::So3::identity());
        assert_eq!(delta.velocity.into_rows(), [[2.0 * dt], [0.0], [0.0]]);
        assert_eq!(delta.position.into_rows(), [[dt * dt], [0.0], [0.0]]);

        motion.reset();
        assert_eq!(motion.delta(), vio_imu::MotionDelta::identity());
        assert_eq!(motion.biases(), (gyro_bias, accel_bias));
    }
}
