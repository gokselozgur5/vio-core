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
