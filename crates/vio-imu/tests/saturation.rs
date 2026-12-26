use vio_imu::{MotionIntegrator, MotionSample, SaturationMonitor};
use vio_math::Vec3;

fn vector(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

fn sample(timestamp_ns: i64) -> MotionSample {
    MotionSample {
        timestamp_ns,
        angular_velocity: vector([0.0, 0.0, -4.0]),
        acceleration: vector([16.0, 15.999, 0.0]),
    }
}

#[test]
fn flags_only_the_axes_meeting_their_limit() {
    let mut monitor = SaturationMonitor::new(4.0, 16.0).unwrap();
    monitor.observe(&sample(0));

    assert_eq!(monitor.flags().accel, [true, false, false]);
    assert_eq!(monitor.flags().gyro, [false, false, true]);
}
