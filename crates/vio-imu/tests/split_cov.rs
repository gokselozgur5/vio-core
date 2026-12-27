//! Propagated covariance of split spans against noisy replays of the samples.

use vio_imu::{ImageSpan, ImuNoise, MotionDelta, MotionIntegrator, MotionSample};
use vio_math::Vec3;

const REPLAYS: usize = 40_000;
// Per-sample deviation of the gyroscope (rad/s) and accelerometer (m/s^2).
const DEVIATION: [f64; 2] = [1e-3, 1e-2];
// One standard error of a sample variance over the replays is 0.7 percent.
const BAND: f64 = 0.03;

// Uniform bits from xorshift64*, turned into one normal draw by Box-Muller.
fn normal(state: &mut u64) -> f64 {
    let mut uniform = || {
        *state ^= *state >> 12;
        *state ^= *state << 25;
        *state ^= *state >> 27;
        let bits = state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11;
        (bits as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let radius = (-2.0 * uniform().ln()).sqrt();
    radius * (core::f64::consts::TAU * uniform()).cos()
}

// Three samples 10 ms apart with constant readings, plus noise if seeded.
fn trace(mut seed: Option<&mut u64>) -> [MotionSample; 3] {
    core::array::from_fn(|k| {
        let mut read = |value: f64, deviation: f64| {
            let noise = seed.as_deref_mut().map_or(0.0, normal);
            [value + deviation * noise]
        };
        MotionSample {
            timestamp_ns: k as i64 * 10_000_000,
            angular_velocity: Vec3::from_rows([0.2, -0.1, 0.3].map(|v| read(v, DEVIATION[0]))),
            acceleration: Vec3::from_rows([0.0, 0.0, 9.81].map(|v| read(v, DEVIATION[1]))),
        }
    })
}

fn parts(
    samples: &[MotionSample; 3],
    image_ns: i64,
    start: &MotionIntegrator,
) -> [MotionIntegrator; 2] {
    let span = ImageSpan::new(samples).unwrap();
    let (before, after) = span.split_at(image_ns).unwrap();
    [before, after].map(|part| {
        let mut integrator = start.clone();
        part.integrate(&mut integrator).unwrap();
        integrator
    })
}
