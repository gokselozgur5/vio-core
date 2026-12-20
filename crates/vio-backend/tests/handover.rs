use vio_backend::StationaryThresholds;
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

fn vec3(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

fn sample(index: i64, force: [f64; 3], rate: [f64; 3]) -> MotionSample {
    MotionSample {
        timestamp_ns: index * 10_000_000,
        acceleration: vec3(force),
        angular_velocity: vec3(rate),
    }
}

fn still<const N: usize>() -> [MotionSample; N] {
    core::array::from_fn(|i| sample(i as i64, [0.0, 0.0, 9.75], [0.0; 3]))
}

fn spinning<const N: usize>() -> [MotionSample; N] {
    core::array::from_fn(|i| sample(i as i64, [0.0, 0.0, 9.75], [0.0, 0.0, 0.2]))
}
