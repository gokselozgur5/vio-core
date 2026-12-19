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

#[test]
fn gyro_bias_columns_match_noncommuting_reintegrations() {
    let samples = [
        sample(0, [1.3, 0.1, -0.2], [1.0, 2.0, 3.0]),
        sample(140_000_000, [0.1, -1.8, -0.2], [-2.0, 3.0, 1.0]),
        sample(510_000_000, [0.1, 0.1, 1.5], [4.0, -1.0, 2.0]),
        sample(740_000_000, [f64::NAN; 3], [f64::NAN; 3]),
    ];
    let integrate = |bias| {
        let mut motion = MotionIntegrator::new(vector(bias), vector([0.2, -0.3, 0.4])).unwrap();
        motion.integrate(&samples).unwrap();
        motion
    };
    let bias = [0.1, 0.1, -0.2];
    let nominal = integrate(bias);
    let inverse = nominal.delta().rotation.inverse();
    let jacobians = [
        nominal.rotation_gyro_bias_jacobian(),
        nominal.velocity_gyro_bias_jacobian(),
        nominal.position_gyro_bias_jacobian(),
    ];
    let coordinates = |bias| {
        let delta = integrate(bias).delta();
        let tangent = inverse.compose(&delta.rotation).unwrap().log();
        [tangent, delta.velocity, delta.position].map(Vec3::into_rows)
    };
    let h = 1e-7;
    for column in 0..3 {
        let mut plus_bias = bias;
        let mut minus_bias = bias;
        plus_bias[column] += h;
        minus_bias[column] -= h;
        let plus = coordinates(plus_bias);
        let minus = coordinates(minus_bias);
        for (increment, jacobian) in jacobians.iter().enumerate() {
            for (axis, row) in jacobian.into_rows().iter().enumerate() {
                let expected = (plus[increment][axis][0] - minus[increment][axis][0]) / (2.0 * h);
                let actual = row[column];
                assert!(
                    (actual - expected).abs() < 1e-6,
                    "{increment}/{axis}/{column}: {actual} vs {expected}"
                );
            }
        }
    }
}
