use core::num::NonZeroU64;
use vio_imu::{GapOutcome, ImuNoise, MotionIntegrator, MotionSample};
use vio_math::Vec3;

fn assert_same(actual: &MotionIntegrator, expected: &MotionIntegrator) {
    assert_eq!(actual.delta(), expected.delta());
    assert_eq!(actual.covariance(), expected.covariance());
    for getter in [
        MotionIntegrator::rotation_gyro_bias_jacobian,
        MotionIntegrator::velocity_gyro_bias_jacobian,
        MotionIntegrator::velocity_accel_bias_jacobian,
        MotionIntegrator::position_gyro_bias_jacobian,
        MotionIntegrator::position_accel_bias_jacobian,
    ] {
        assert_eq!(getter(actual), getter(expected));
    }
}

#[test]
fn missing_packet_preserves_accumulator_and_allows_retry() {
    let max_gap = NonZeroU64::new(10).unwrap();
    let sample = |timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: Vec3::from_rows([[1.0_f64], [2.0], [3.0]]),
        acceleration: Vec3::from_rows([[4.0], [5.0], [6.0]]),
    };
    let noise = ImuNoise::diagonal([0.1_f64; 6]).unwrap();
    let mut motion = MotionIntegrator::with_noise(Vec3::zeros(), Vec3::zeros(), noise).unwrap();
    assert_eq!(
        motion.integrate_bounded(&[sample(0), sample(10)], max_gap),
        Ok(GapOutcome::Integrated)
    );
    let mut control = motion.clone();
    assert_eq!(
        motion.integrate_bounded(&[sample(10), sample(20), sample(31)], max_gap),
        Ok(GapOutcome::Gap {
            start_ns: 20,
            end_ns: 31
        })
    );
    assert_same(&motion, &control);

    let retry = [sample(10), sample(20), sample(30)];
    assert_eq!(
        motion.integrate_bounded(&retry, max_gap),
        Ok(GapOutcome::Integrated)
    );
    control.integrate(&retry).unwrap();
    assert_same(&motion, &control);
}
