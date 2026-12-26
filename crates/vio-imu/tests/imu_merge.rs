use vio_imu::{MotionSample, Preintegrated};
use vio_math::Vec3;

fn vector(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

fn sample(seconds: i64, rate_z: f64, accel: [f64; 3]) -> MotionSample {
    MotionSample {
        timestamp_ns: seconds * 1_000_000_000,
        angular_velocity: vector([0.0, 0.0, rate_z]),
        acceleration: vector(accel),
    }
}

fn interval(samples: &[MotionSample]) -> Preintegrated {
    <Preintegrated>::integrate(samples, vector([0.0; 3]), vector([0.0; 3])).unwrap()
}

fn assert_close<const N: usize>(actual: [[f64; N]; 3], expected: [[f64; N]; 3]) {
    for (a, e) in actual.iter().flatten().zip(expected.iter().flatten()) {
        assert!((a - e).abs() < 1e-9, "{actual:?} != {expected:?}");
    }
}

#[test]
fn rotates_the_second_increment_by_the_first_rotation() {
    let quarter = core::f64::consts::FRAC_PI_2;
    let turn = interval(&[0, 1].map(|t| sample(t, quarter, [0.0; 3])));
    let push = interval(&[1, 2].map(|t| sample(t, 0.0, [1.0, 0.0, 0.0])));
    let merged = turn.merge(&push).unwrap().delta();

    assert_close(merged.velocity.into_rows(), [[0.0], [1.0], [0.0]]);
    assert_close(merged.position.into_rows(), [[0.0], [0.5], [0.0]]);
    assert_close(
        merged.rotation.matrix().into_rows(),
        turn.delta().rotation.matrix().into_rows(),
    );
}

#[test]
fn matches_integration_of_the_concatenated_noncommuting_trace() {
    let mut samples = [
        sample(0, 0.7, [1.0, 2.0, 0.0]),
        sample(1, -0.2, [0.0, 1.0, 3.0]),
        sample(3, 0.4, [2.0, 0.0, 1.0]),
    ];
    samples[1].angular_velocity = vector([0.9, 0.1, -0.2]);
    let merged = interval(&samples[..2])
        .merge(&interval(&samples[1..]))
        .unwrap();
    let whole = interval(&samples);
    let (merged, whole) = (merged.delta(), whole.delta());

    assert_close(merged.velocity.into_rows(), whole.velocity.into_rows());
    assert_close(merged.position.into_rows(), whole.position.into_rows());
    assert_close(
        merged.rotation.matrix().into_rows(),
        whole.rotation.matrix().into_rows(),
    );
}
