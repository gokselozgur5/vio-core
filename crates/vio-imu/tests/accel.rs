use vio_imu::{MotionIntegrator, MotionSample};
use vio_math::Vec3;

fn vector<T: vio_math::Scalar>(values: [T; 3]) -> Vec3<T> {
    Vec3::from_rows(values.map(|value| [value]))
}

#[test]
fn constant_orientation_matches_closed_form_across_calls() {
    let rate = vector([0.25_f32, -0.5, 0.75]);
    let bias = vector([0.25, -0.5, 0.75]);
    let mut motion = MotionIntegrator::<f32>::new(rate, bias).unwrap();
    let sample = |timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: rate,
        acceleration: vector([1.25, 1.5, 3.75]),
    };
    let samples = [sample(0), sample(250_000_000), sample(1_500_000_000)];
    motion.integrate(&samples[..2]).unwrap();
    motion.integrate(&samples[1..]).unwrap();

    let diagonal = |value| {
        core::array::from_fn(|i| core::array::from_fn(|j| if i == j { value } else { 0.0 }))
    };
    assert_eq!(
        motion.velocity_accel_bias_jacobian().into_rows(),
        diagonal(-1.5)
    );
    assert_eq!(
        motion.position_accel_bias_jacobian().into_rows(),
        diagonal(-1.125)
    );
    assert_eq!(motion.delta().velocity, vector([1.5, 3.0, 4.5]));
    assert_eq!(motion.delta().position, vector([1.125, 2.25, 3.375]));
}
