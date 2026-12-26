use vio_imu::{ImageSpan, MotionSample};
use vio_math::Vec3;

fn sample(timestamp_ns: i64, rate: f64) -> MotionSample {
    MotionSample {
        timestamp_ns,
        angular_velocity: Vec3::from_rows([[0.0], [0.0], [rate]]),
        acceleration: Vec3::from_rows([[rate], [0.0], [0.0]]),
    }
}

fn trace() -> [MotionSample; 3] {
    [
        sample(0, 1.0),
        sample(10_000_000, 2.0),
        sample(25_000_000, 4.0),
    ]
}

#[test]
fn covers_the_trace_from_first_to_last_sample() {
    let samples = trace();
    let span = ImageSpan::new(&samples).unwrap();
    assert_eq!(span.duration_ns(), 25_000_000);
    assert_eq!(span.samples().count(), 3);
}
