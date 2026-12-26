use vio_imu::{ImuNoise, MotionIntegrator, MotionSample};
use vio_math::Vec3;

const DURATION_S: f64 = 0.5;
const DENSITY: f64 = 0.04;

fn zero() -> Vec3<f64> {
    Vec3::zeros()
}

fn sample(timestamp_ns: i64) -> MotionSample {
    MotionSample {
        timestamp_ns,
        angular_velocity: zero(),
        acceleration: zero(),
    }
}

fn velocity_variance(period_ns: i64, sample_variance: f64) -> f64 {
    let noise = ImuNoise::<f64>::diagonal([0.0, 0.0, 0.0, sample_variance, 0.0, 0.0]).unwrap();
    let mut samples = Vec::new();
    let mut timestamp_ns = 0;
    while timestamp_ns <= 500_000_000 {
        samples.push(sample(timestamp_ns));
        timestamp_ns += period_ns;
    }
    let mut motion = MotionIntegrator::with_noise(zero(), zero(), noise).unwrap();
    motion.integrate(&samples).unwrap();
    motion.covariance().matrix().into_rows()[3][3]
}

#[test]
fn two_rates_match_analytic_velocity_variance() {
    for period_ns in [500_000_000, 250_000_000] {
        let dt = period_ns as f64 / 1_000_000_000.0;
        // Each of the two end samples carries half the weight of an inner one.
        let expected = DENSITY * (DURATION_S - 0.5 * dt);
        let actual = velocity_variance(period_ns, DENSITY / dt);
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }
}

#[test]
fn per_sample_density_interpretation_misses_analytic_variance() {
    let analytic = DENSITY * (DURATION_S - 0.25);
    let mistaken = velocity_variance(500_000_000, DENSITY);
    let per_sample = DENSITY * DURATION_S * 0.25;
    assert!((mistaken - per_sample).abs() < 1e-12);
    assert!((mistaken - analytic).abs() > 1e-6);
}
