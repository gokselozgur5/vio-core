use vio_imu::{integrate_angular_interval, AngularSample};
use vio_math::{So3, Vec3, VioError};

fn sample(timestamp_ns: i64, rate: [f64; 3]) -> AngularSample {
    AngularSample {
        timestamp_ns,
        angular_velocity: Vec3::from_rows(rate.map(|value| [value])),
    }
}

fn assert_rotation(actual: So3<f64>, expected: So3<f64>) {
    let actual = actual.matrix().into_rows();
    let expected = expected.matrix().into_rows();
    for (actual, expected) in actual
        .into_iter()
        .flatten()
        .zip(expected.into_iter().flatten())
    {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }
}

#[test]
fn integrates_constant_rate_over_irregular_intervals() {
    let rate = [0.0, 0.0, 2.0];
    let samples = [
        sample(0, rate),
        sample(10_000_000, rate),
        sample(140_000_000, rate),
        sample(500_000_000, rate),
    ];
    let (sin, cos) = 1.0_f64.sin_cos();
    let expected = So3::from_matrix(vio_math::Matrix::from_rows([
        [cos, -sin, 0.0],
        [sin, cos, 0.0],
        [0.0, 0.0, 1.0],
    ]))
    .unwrap();

    assert_rotation(integrate_angular_interval(&samples).unwrap(), expected);
}

#[test]
fn adjacent_windows_share_only_the_boundary() {
    let quarter_turn = core::f64::consts::FRAC_PI_2;
    let samples = [
        sample(0, [quarter_turn, 0.0, 0.0]),
        sample(1_000_000_000, [0.0, quarter_turn, 0.0]),
        sample(2_000_000_000, [0.0; 3]),
    ];
    let first = integrate_angular_interval(&samples[..2]).unwrap();
    let second = integrate_angular_interval(&samples[1..]).unwrap();
    let whole = integrate_angular_interval(&samples).unwrap();

    assert_rotation(first.compose(&second).unwrap(), whole);
    let expected = So3::from_matrix(vio_math::Matrix::from_rows([
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]))
    .unwrap();
    assert_rotation(whole, expected);
}

#[test]
fn preserves_nanosecond_differences_at_large_timestamps() {
    let samples = [
        sample(i64::MAX - 1, [0.0, 0.0, 1.0]),
        sample(i64::MAX, [0.0; 3]),
    ];
    let rotation = integrate_angular_interval(&samples).unwrap();
    assert!((rotation.matrix().into_rows()[1][0] - 1e-9).abs() < 1e-18);
}

#[test]
fn rejects_short_and_nonmonotonic_intervals() {
    let first = sample(0, [1.0, 0.0, 0.0]);
    for samples in [&[][..], &[first][..]] {
        assert_eq!(
            integrate_angular_interval(samples).unwrap_err(),
            VioError::InvalidImuSample
        );
    }

    let second = sample(10, [0.0; 3]);
    for last in [sample(9, [0.0; 3]), second] {
        assert_eq!(
            integrate_angular_interval(&[first, second, last]).unwrap_err(),
            VioError::NonMonotonicTimestamp
        );
    }
}

#[test]
fn rejects_overflow_and_invalid_rates() {
    let samples = [sample(i64::MIN, [0.0; 3]), sample(i64::MAX, [0.0; 3])];
    assert_eq!(
        integrate_angular_interval(&samples).unwrap_err(),
        VioError::InvalidParameter
    );

    for (rate, error) in [
        ([f64::NAN, 0.0, 0.0], VioError::NonFiniteInput),
        ([0.0, f64::INFINITY, 0.0], VioError::NonFiniteInput),
        ([25.0, 25.0, 0.0], VioError::InvalidImuSample),
        ([f64::MAX, 0.0, 0.0], VioError::InvalidImuSample),
    ] {
        let samples = [sample(0, rate), sample(1, [0.0; 3])];
        assert_eq!(integrate_angular_interval(&samples).unwrap_err(), error);
    }
}
