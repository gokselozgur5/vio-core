use vio_imu::{MotionIntegrator, MotionSample};
use vio_math::{So3, Vec3, VioError};

const LIMIT: f64 = 1e-4;
const DURATION_NS: i64 = 200_000_000;

fn vector(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

fn norm(value: Vec3<f64>) -> f64 {
    let [[x], [y], [z]] = value.into_rows();
    x.hypot(y).hypot(z)
}

fn replay(
    samples: &[MotionSample],
    gyro: Vec3<f64>,
    accel: Vec3<f64>,
) -> Result<MotionIntegrator, VioError> {
    let mut motion = MotionIntegrator::new(gyro, accel)?;
    motion.integrate(samples)?;
    Ok(motion)
}

#[test]
fn relinearizes_rotation_at_zero_specific_force() -> Result<(), VioError> {
    let zero = vector([0.0; 3]);
    let samples = [0, 80_000_000, DURATION_NS].map(|timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: vector([3.0, -2.0, 1.0]),
        acceleration: zero,
    });
    let gyro = vector([0.0, 0.02, 0.0]);
    let nominal = replay(&samples, zero, zero)?;
    let reference = replay(&samples, gyro, zero)?.delta();
    let tangent = nominal.rotation_gyro_bias_jacobian().checked_mul(&gyro)?;
    let corrected = nominal.delta().rotation.compose(&So3::exp(&tangent)?)?;
    let angle = norm(reference.rotation.inverse().compose(&corrected)?.log());
    assert!(
        angle < LIMIT,
        "angle error {angle:e} rad at gyro bias {gyro:?}"
    );
    assert_eq!(reference.velocity, zero);
    assert_eq!(reference.position, zero);
    Ok(())
}
