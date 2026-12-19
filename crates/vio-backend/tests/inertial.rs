use vio_backend::{InertialFactor, NavigationState};
use vio_imu::{ImuNoise, MotionSample};
use vio_math::{Matrix, Se3, So3, Vec3};

const SPAN: [i64; 2] = [0, 1_000_000_000];

fn vector(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::from_rows([[x], [y], [z]])
}

fn samples() -> [MotionSample; 3] {
    [SPAN[0], 500_000_000, SPAN[1]].map(|timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: vector(0.0, 0.0, 0.4),
        acceleration: vector(0.0, 0.0, 2.0),
    })
}

fn factor() -> InertialFactor {
    let noise = ImuNoise::<f64>::diagonal([1.0; 6]).unwrap();
    InertialFactor::<f64>::from_samples(
        &samples(),
        Vec3::zeros(),
        Vec3::zeros(),
        noise,
        Matrix::identity(),
    )
    .unwrap()
}

fn states() -> [NavigationState; 2] {
    [0.0, 1.0].map(|t| NavigationState {
        pose: Se3 {
            rot: So3::exp(&vector(0.0, 0.0, 0.7 + 0.4 * t)).unwrap(),
            trans: vector(1.0 + 3.0 * t, 2.0, 4.0 - 4.0 * t * t),
        },
        velocity: vector(3.0, 0.0, -8.0 * t),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    })
}

#[test]
fn exact_two_keyframe_motion() {
    let [start, end] = states();
    let residual = factor()
        .residual(&start, &end, SPAN, vector(0.0, 0.0, -10.0))
        .unwrap();
    assert!(residual.iter().all(|x| x.abs() < 1e-10), "{residual:?}");
}
