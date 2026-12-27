use vio_imu::{ImuNoise, MotionIntegrator, MotionSample};
use vio_math::{Vec3, VioError};

fn vector(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

fn stream(spike: f64) -> [MotionSample; 21] {
    core::array::from_fn(|i| MotionSample {
        timestamp_ns: i as i64 * 5_000_000,
        angular_velocity: vector(if i == 10 {
            [spike, 0.0, 0.0]
        } else {
            [1.0, 0.5, 0.0]
        }),
        acceleration: vector([0.0, 0.0, 9.81]),
    })
}

fn integrator() -> MotionIntegrator<f64> {
    let noise = ImuNoise::diagonal([1e-4, 1e-4, 1e-4, 1e-2, 1e-2, 1e-2]).unwrap();
    MotionIntegrator::with_noise(vector([0.0; 3]), vector([0.0; 3]), noise).unwrap()
}

#[test]
fn saturated_reading_is_clamped_and_reported() {
    let mut clamped = integrator();
    assert_eq!(clamped.integrate_saturating(&stream(36.0), 4.0), Ok(1));
    let mut limited = integrator();
    limited.integrate(&stream(35.0)).unwrap();
    assert_eq!(clamped.delta(), limited.delta());

    let mut strict = integrator();
    let result = strict.integrate(&stream(36.0));
    assert_eq!(result, Err(VioError::InvalidImuSample));
    assert_eq!(strict.delta(), integrator().delta());
}
