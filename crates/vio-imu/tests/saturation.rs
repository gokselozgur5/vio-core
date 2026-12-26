use vio_imu::{MotionIntegrator, MotionSample, SaturationFlags, SaturationMonitor};
use vio_math::{Vec3, VioError};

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

#[test]
fn reset_clears_flags_and_observation_leaves_the_increments_unchanged() {
    let samples = [sample(0), sample(5_000_000)];
    let integrator = || MotionIntegrator::new(vector([0.0; 3]), vector([0.0; 3])).unwrap();
    let mut alone = integrator();
    alone.integrate(&samples).unwrap();

    let mut monitor = SaturationMonitor::new(4.0, 16.0).unwrap();
    samples.iter().for_each(|sample| monitor.observe(sample));
    let mut monitored = integrator();
    monitored.integrate(&samples).unwrap();
    assert_eq!(monitored.delta(), alone.delta());

    monitor.reset();
    assert_eq!(monitor.flags(), SaturationFlags::default());
}

#[test]
fn rejects_limits_that_are_not_finite_and_positive() {
    for limit in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        for (gyro, accel) in [(limit, 16.0), (4.0, limit)] {
            let error = SaturationMonitor::new(gyro, accel).unwrap_err();
            assert_eq!(error, VioError::InvalidParameter);
        }
    }
}

#[test]
fn flags_stay_set_until_reset() {
    let reading = |angular_velocity, acceleration| MotionSample {
        timestamp_ns: 0,
        angular_velocity: vector(angular_velocity),
        acceleration: vector(acceleration),
    };
    let mut monitor = SaturationMonitor::new(4.0, 16.0).unwrap();
    monitor.observe(&reading([0.0, 4.5, 0.0], [0.0, 0.0, -16.0]));
    monitor.observe(&reading([0.0; 3], [0.0; 3]));
    monitor.observe(&reading([-4.0, 3.999, 0.0], [0.0; 3]));

    assert_eq!(monitor.flags().gyro, [true, true, false]);
    assert_eq!(monitor.flags().accel, [false, false, true]);

    monitor.reset();
    monitor.observe(&reading([0.0; 3], [15.9, 17.0, 0.0]));
    assert_eq!(monitor.flags().accel, [false, true, false]);
    assert_eq!(monitor.flags().gyro, [false; 3]);
}
