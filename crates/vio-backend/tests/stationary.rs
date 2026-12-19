use vio_backend::{initialize_stationary, StationaryError, StationaryThresholds};
use vio_imu::MotionSample;
use vio_math::Vec3;

const LIMITS: StationaryThresholds = StationaryThresholds {
    min_samples: 3,
    min_duration_ns: 20_000_000,
    max_gap_ns: 10_000_000,
    gravity_magnitude: 9.75,
    gravity_tolerance: 0.02,
    max_accel_deviation: 0.02,
    max_gyro_deviation: 0.002,
    max_angular_speed: 0.1,
};

fn sample(index: i64, force: [f64; 3], rate: [f64; 3]) -> MotionSample {
    MotionSample {
        timestamp_ns: index * 10_000_000,
        acceleration: Vec3::from_rows(force.map(|value| [value])),
        angular_velocity: Vec3::from_rows(rate.map(|value| [value])),
    }
}

#[test]
fn rejects_translation_scatter_and_constant_spin() {
    let mut samples = [
        sample(0, [0.0, 0.0, 9.75], [0.0; 3]),
        sample(1, [0.0, 0.0, 9.75], [0.0; 3]),
        sample(2, [0.0, 0.0, 9.75], [0.0; 3]),
    ];
    samples[1].acceleration = Vec3::from_rows([[0.0], [0.15], [9.75]]);
    assert_eq!(
        initialize_stationary(&samples, &LIMITS),
        Err(StationaryError::MotionDetected)
    );

    for sample in &mut samples {
        sample.acceleration = Vec3::from_rows([[0.0], [0.0], [9.75]]);
        sample.angular_velocity = Vec3::from_rows([[0.0], [0.0], [0.2]]);
    }
    assert_eq!(
        initialize_stationary(&samples, &LIMITS),
        Err(StationaryError::MotionDetected)
    );
}

fn noise(seed: &mut u32) -> f64 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    f64::from(*seed) / f64::from(u32::MAX) - 0.5
}

#[test]
fn estimates_tilt_and_bias_with_independently_seeded_noise() {
    let force = [2.25, 3.0, 9.0];
    let bias = [0.01, -0.02, 0.03];
    let (mut accel_seed, mut gyro_seed) = (42, 123);
    let samples: [_; 64] = core::array::from_fn(|i| {
        sample(
            i as i64,
            force.map(|value| value + 0.004 * noise(&mut accel_seed)),
            bias.map(|value| value + 0.0004 * noise(&mut gyro_seed)),
        )
    });
    let estimate = initialize_stationary(&samples, &LIMITS).unwrap();
    for ([actual], expected) in estimate
        .gravity_direction
        .into_rows()
        .into_iter()
        .zip(force)
    {
        assert!((actual + expected / 9.75).abs() < 0.0005);
    }
    for ([actual], expected) in estimate.gyro_bias.into_rows().into_iter().zip(bias) {
        assert!((actual - expected).abs() < 0.0002);
    }
}

#[test]
fn near_inversion_has_a_gravity_direction_for_f32_samples() {
    let samples: [_; 3] = core::array::from_fn(|i| MotionSample {
        timestamp_ns: i as i64 * 10_000_000,
        acceleration: Vec3::from_rows([[0.0001_f32], [0.0], [-9.75]]),
        angular_velocity: Vec3::from_rows([[0.0]; 3]),
    });
    let estimate = initialize_stationary(&samples, &LIMITS).unwrap();
    let [[x], [y], [z]] = estimate.gravity_direction.into_rows();
    assert!((x + 0.0001 / 9.75).abs() < 1e-10);
    assert_eq!(y, 0.0);
    assert!((z - 1.0).abs() < 1e-9);
}

#[test]
fn validates_interval_support_and_timestamps() {
    let mut samples =
        core::array::from_fn::<_, 3, _>(|i| sample(i as i64, [0.0, 0.0, 9.75], [0.0; 3]));
    assert_eq!(
        initialize_stationary(&samples[..2], &LIMITS),
        Err(StationaryError::InsufficientSupport)
    );
    samples[2].timestamp_ns -= 1;
    assert_eq!(
        initialize_stationary(&samples, &LIMITS),
        Err(StationaryError::InsufficientSupport)
    );
    samples[2].timestamp_ns += 2;
    assert_eq!(
        initialize_stationary(&samples, &LIMITS),
        Err(StationaryError::InsufficientSupport)
    );
    samples[2].timestamp_ns = samples[1].timestamp_ns;
    assert_eq!(
        initialize_stationary(&samples, &LIMITS),
        Err(StationaryError::NonMonotonicTimestamp)
    );

    for (sample, time) in samples.iter_mut().zip([i64::MIN, -1, 0]) {
        sample.timestamp_ns = time;
    }
    let limits = StationaryThresholds {
        max_gap_ns: i64::MAX,
        ..LIMITS
    };
    assert_eq!(
        initialize_stationary(&samples, &limits),
        Err(StationaryError::TimestampOverflow)
    );
}

#[test]
fn rejects_wrong_gravity_magnitude_and_nonfinite_measurements() {
    for force in [[0.0; 3], [0.0, 0.0, 10.0]] {
        let samples = core::array::from_fn::<_, 3, _>(|i| sample(i as i64, force, [0.0; 3]));
        assert_eq!(
            initialize_stationary(&samples, &LIMITS),
            Err(StationaryError::MotionDetected)
        );
    }
    let mut samples =
        core::array::from_fn::<_, 3, _>(|i| sample(i as i64, [0.0, 0.0, 9.75], [0.0; 3]));
    samples[2].angular_velocity = Vec3::from_rows([[f64::NAN], [0.0], [0.0]]);
    assert_eq!(
        initialize_stationary(&samples, &LIMITS),
        Err(StationaryError::NonFiniteMeasurement)
    );
}

#[test]
fn rejects_invalid_thresholds() {
    for tolerance in [f64::NAN, f64::INFINITY, -0.1, LIMITS.gravity_magnitude] {
        let limits = StationaryThresholds {
            gravity_tolerance: tolerance,
            ..LIMITS
        };
        assert_eq!(
            initialize_stationary::<f64>(&[], &limits),
            Err(StationaryError::InvalidThresholds)
        );
    }
}

#[test]
fn rejects_gyro_scatter_even_below_the_angular_speed_limit() {
    let samples = [
        sample(0, [0.0, 0.0, 9.75], [0.0, 0.0, -0.01]),
        sample(1, [0.0, 0.0, 9.75], [0.0; 3]),
        sample(2, [0.0, 0.0, 9.75], [0.0, 0.0, 0.01]),
    ];
    assert_eq!(
        initialize_stationary(&samples, &LIMITS),
        Err(StationaryError::MotionDetected)
    );
}
