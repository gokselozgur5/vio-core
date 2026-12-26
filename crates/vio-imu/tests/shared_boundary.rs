use vio_imu::{MotionDelta, MotionIntegrator, MotionSample};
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

fn state(motion: &MotionIntegrator) -> (MotionDelta, Matrix<f64, 9, 9>) {
    (motion.delta(), motion.covariance().matrix())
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
