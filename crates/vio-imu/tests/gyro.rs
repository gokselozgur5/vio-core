use vio_imu::{MotionIntegrator, MotionSample};
use vio_math::Vec3;

fn vector(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

fn sample(timestamp_ns: i64, rate: [f64; 3], accel: [f64; 3]) -> MotionSample {
    MotionSample {
        timestamp_ns,
        angular_velocity: vector(rate),
        acceleration: vector(accel),
    }
}

#[test]
fn single_interval_uses_starting_rotation_and_reset_clears_derivatives() {
    let bias = [0.1, 0.2, 0.3];
    let mut motion = MotionIntegrator::new(vector(bias), vector([0.0; 3])).unwrap();
    let start = sample(0, bias, [3.0, -4.0, 2.0]);
    let end = sample(500_000_000, [f64::NAN; 3], [f64::NAN; 3]);
    motion.integrate(&[start, end]).unwrap();
    let expected = [[-0.5, 0.0, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, -0.5]];
    assert_eq!(motion.rotation_gyro_bias_jacobian().into_rows(), expected);
    assert_eq!(
        motion.velocity_gyro_bias_jacobian().into_rows(),
        [[0.0; 3]; 3]
    );
    assert_eq!(
        motion.position_gyro_bias_jacobian().into_rows(),
        [[0.0; 3]; 3]
    );

    motion.reset();
    assert_eq!(
        motion.rotation_gyro_bias_jacobian().into_rows(),
        [[0.0; 3]; 3]
    );
    assert_eq!(motion.biases().0, vector(bias));
    motion.integrate(&[start, end]).unwrap();
    assert_eq!(motion.rotation_gyro_bias_jacobian().into_rows(), expected);
}
