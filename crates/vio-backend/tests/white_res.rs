use vio_backend::{InertialFactor, NavigationState};
use vio_imu::{ImuNoise, MotionSample};
use vio_math::{Matrix, Se3, So3, Vec3};
fn axial(z: f64) -> Vec3<f64> {
    Vec3::from_rows([[0.0], [0.0], [z]])
}

#[test]
fn correlated_motion_matches_dense_quadratic_form() {
    let span = [0, 1_000_000_000];
    let zero = axial(0.0);
    let samples = [span[0], 500_000_000, span[1]].map(|timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: zero,
        acceleration: zero,
    });
    let factor = InertialFactor::<f64>::from_samples(
        &samples,
        zero,
        zero,
        ImuNoise::<f64>::diagonal([1.0; 6]).unwrap(),
        Matrix::identity(),
    )
    .unwrap();
    let start = NavigationState {
        pose: Se3::identity(),
        velocity: zero,
        gyro_bias: zero,
        accel_bias: zero,
    };
    let raw = [0.125, 0.25, 0.375];
    let mut end = start;
    end.pose.rot = So3::exp(&axial(raw[0])).unwrap();
    end.velocity = axial(raw[1]);
    end.pose.trans = axial(raw[2]);
    // Two half-second steps give axial rotation variance 3/8 and
    // velocity-position covariance [[3/8, 3/16], [3/16, 13/128]].
    let [r, v, p] = raw;
    let expected =
        8.0 / 3.0 * r * r + v * (104.0 / 3.0 * v - 64.0 * p) + p * (128.0 * p - 64.0 * v);
    let blocks = factor
        .residual_block_squared_norms(&start, &end, span, zero)
        .unwrap();
    for (block, reference) in blocks.into_iter().zip([1.0 / 24.0, 1.0 / 6.0, 8.0]) {
        assert!((block - reference).abs() < 1e-12);
    }
    let residual = factor.residual(&start, &end, span, zero).unwrap();
    assert!((blocks.iter().sum::<f64>() - expected).abs() < 1e-12);
    let norm = residual.iter().map(|value| value * value).sum::<f64>();
    assert!((norm - expected).abs() < 1e-12);
}
