use vio_backend::{InertialFactor, NavigationState};
use vio_imu::{ImuNoise, MotionSample};
use vio_math::{Matrix, Se3, Vec3, VioError};

const SPAN: [i64; 2] = [0, 100_000_000];

fn vector(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

// The stream of the saturation tests in `vio-imu`, with one reading replaced.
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

fn noise() -> ImuNoise<f64> {
    ImuNoise::diagonal([1e-4, 1e-4, 1e-4, 1e-2, 1e-2, 1e-2]).unwrap()
}

fn strict(spike: f64) -> Result<InertialFactor, VioError> {
    InertialFactor::<f64>::from_samples(
        &stream(spike),
        Vec3::zeros(),
        Vec3::zeros(),
        noise(),
        Matrix::identity(),
    )
}

fn saturating(inflation: f64) -> (InertialFactor, usize) {
    InertialFactor::<f64>::from_samples_saturating(
        &stream(36.0),
        Vec3::zeros(),
        Vec3::zeros(),
        noise(),
        Matrix::identity(),
        inflation,
    )
    .unwrap()
}

fn state() -> NavigationState {
    NavigationState {
        pose: Se3::identity(),
        velocity: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    }
}

#[test]
fn strict_constructor_still_rejects_a_saturated_reading() {
    assert!(matches!(strict(36.0), Err(VioError::InvalidImuSample)));
}

#[test]
fn saturating_constructor_reports_the_clamped_reading() {
    assert_eq!(saturating(4.0).1, 1);
}

#[test]
fn clamped_reading_gives_the_residual_of_the_limit() {
    let residual = |factor: InertialFactor| {
        factor
            .residual(&state(), &state(), SPAN, Vec3::zeros())
            .unwrap()
    };
    let limited = strict(35.0).unwrap();
    assert_eq!(residual(saturating(1.0).0), residual(limited));
}

#[test]
fn inflation_lowers_the_weight_of_the_motion_blocks() {
    let norm = |inflation| -> f64 {
        saturating(inflation)
            .0
            .residual_block_squared_norms(&state(), &state(), SPAN, Vec3::zeros())
            .unwrap()
            .into_iter()
            .sum()
    };
    // Only the intervals next to the clamped reading are inflated, so the
    // ratio stays well above the 0.25 of an inflated finished covariance.
    let ratio = norm(4.0) / norm(1.0);
    assert!(ratio > 0.5 && ratio < 0.95, "ratio {ratio}");
}
