use vio_imu::{MergeError, MotionSample, Preintegrated};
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

#[test]
fn rejects_a_gap_and_an_overlap() {
    let span = |from, to| interval(&[from, to].map(|t| sample(t, 0.0, [0.0; 3])));
    let first = span(0, 2);

    let gap = MergeError::Gap {
        end_ns: 2_000_000_000,
        start_ns: 3_000_000_000,
    };
    assert_eq!(first.merge(&span(3, 4)).unwrap_err(), gap);
    let overlap = MergeError::Overlap {
        end_ns: 2_000_000_000,
        start_ns: 1_000_000_000,
    };
    assert_eq!(first.merge(&span(1, 4)).unwrap_err(), overlap);
}

#[test]
fn rejects_a_different_bias_reference() {
    let zero = vector([0.0; 3]);
    let other = vector([0.0, 0.0, 0.01]);
    let samples = [1, 2].map(|t| sample(t, 0.0, [0.0; 3]));
    let first = interval(&[0, 1].map(|t| sample(t, 0.0, [0.0; 3])));

    for (gyro, accel) in [(other, zero), (zero, other)] {
        let second = <Preintegrated>::integrate(&samples, gyro, accel).unwrap();
        assert_eq!(first.merge(&second).unwrap_err(), MergeError::BiasMismatch);
    }
}

#[test]
fn exposes_the_merged_span_and_both_biases() {
    let gyro = vector([0.0, 0.0, 0.01]);
    let accel = vector([0.1, 0.0, 0.0]);
    let part = |from, to| {
        let samples = [from, to].map(|t| sample(t, 0.0, [0.0; 3]));
        <Preintegrated>::integrate(&samples, gyro, accel).unwrap()
    };
    let merged = part(0, 1).merge(&part(1, 3)).unwrap();

    assert_eq!(merged.span_ns(), (0, 3_000_000_000));
    let (merged_gyro, merged_accel) = merged.biases();
    assert_eq!(merged_gyro.into_rows(), gyro.into_rows());
    assert_eq!(merged_accel.into_rows(), accel.into_rows());
}

#[test]
fn composes_the_five_bias_jacobians_of_the_split_trace() {
    let mut samples = [
        sample(0, 0.7, [1.0, 2.0, 0.0]),
        sample(1, -0.2, [0.0, 1.0, 3.0]),
        sample(3, 0.4, [2.0, 0.0, 1.0]),
    ];
    samples[1].angular_velocity = vector([0.9, 0.1, -0.2]);
    let biased = |samples: &[MotionSample]| {
        let (gyro, accel) = (vector([0.05, -0.03, 0.02]), vector([0.1, 0.2, -0.1]));
        <Preintegrated>::integrate(samples, gyro, accel).unwrap()
    };
    let merged = biased(&samples[..2])
        .merge(&biased(&samples[1..]))
        .unwrap();
    let whole = biased(&samples);

    for (actual, expected) in [
        (
            merged.rotation_gyro_bias_jacobian(),
            whole.rotation_gyro_bias_jacobian(),
        ),
        (
            merged.velocity_gyro_bias_jacobian(),
            whole.velocity_gyro_bias_jacobian(),
        ),
        (
            merged.position_gyro_bias_jacobian(),
            whole.position_gyro_bias_jacobian(),
        ),
        (
            merged.velocity_accel_bias_jacobian(),
            whole.velocity_accel_bias_jacobian(),
        ),
        (
            merged.position_accel_bias_jacobian(),
            whole.position_accel_bias_jacobian(),
        ),
    ] {
        assert_close(actual.into_rows(), expected.into_rows());
    }
}
