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

// Rotation (right tangent, small angle), velocity and position errors.
fn error(nominal: MotionDelta, replay: MotionDelta) -> [f64; 9] {
    let turn = nominal.rotation.inverse().matrix();
    let turn = turn.checked_mul(&replay.rotation.matrix()).unwrap();
    let r = turn.into_rows();
    let angle = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
    let velocity = (replay.velocity.into_rows(), nominal.velocity.into_rows());
    let position = (replay.position.into_rows(), nominal.position.into_rows());
    core::array::from_fn(|i| match i {
        0..=2 => 0.5 * angle[i],
        3..=5 => velocity.0[i - 3][0] - velocity.1[i - 3][0],
        _ => position.0[i - 6][0] - position.1[i - 6][0],
    })
}

// Sample variance over the replays divided by the propagated variance.
fn ratios(image_ns: i64) -> [[f64; 9]; 2] {
    let variance = DEVIATION.map(|d| d * d);
    let noise = ImuNoise::diagonal(core::array::from_fn(|i| variance[i / 3])).unwrap();
    let zero = Vec3::from_rows([[0.0]; 3]);
    let noisy = MotionIntegrator::with_noise(zero, zero, noise).unwrap();
    // Replays need no covariance, which is slow to condition in debug builds.
    let plain = MotionIntegrator::new(zero, zero).unwrap();
    let nominal = parts(&trace(None), image_ns, &noisy);
    let mut seed = 0x307_u64;
    let mut sum = [[0.0; 9]; 2];
    let mut square = [[0.0; 9]; 2];
    for _ in 0..REPLAYS {
        let replay = parts(&trace(Some(&mut seed)), image_ns, &plain);
        for part in 0..2 {
            let error = error(nominal[part].delta(), replay[part].delta());
            for i in 0..9 {
                sum[part][i] += error[i];
                square[part][i] += error[i] * error[i];
            }
        }
    }
    let n = REPLAYS as f64;
    core::array::from_fn(|part| {
        let propagated = nominal[part].covariance().matrix().into_rows();
        core::array::from_fn(|i| {
            let variance = (square[part][i] - sum[part][i] * sum[part][i] / n) / (n - 1.0);
            variance / propagated[i][i]
        })
    })
}

// Expected ratios are given per part for rotation, velocity and position.
fn assert_ratios(image_ns: i64, expected: [[f64; 3]; 2]) {
    let measured = ratios(image_ns);
    println!("split at {image_ns} ns: {measured:.4?}");
    for (part, expected) in measured.iter().zip(expected) {
        for (i, ratio) in part.iter().enumerate() {
            assert!((ratio - expected[i / 3]).abs() < BAND, "{measured:.4?}");
        }
    }
}

#[test]
fn a_split_on_a_sample_matches_the_propagated_variance() {
    assert_ratios(10_000_000, [[1.0; 3]; 2]);
}

// The boundary is (s1 + s2) / 2, but the integrator takes it as independent of
// s1 with the variance of one sample. With the weights (in ms) that the
// trapezoid rule puts on s0, s1 and s2, the rotation before the image has
// (5, 8.75, 1.25) where propagation assumes (5, 7.5, 2.5) on s0, s1 and the
// boundary: 103.125 / 87.5 = 33/28. Velocity uses the same weights. Position
// weights samples by the time left to the image: 6035.2 / 5703.1. After the
// image the weights are (1.25, 3.75) against (2.5, 2.5): 15.625 / 12.5.
#[test]
fn a_split_between_samples_understates_the_variance_of_both_parts() {
    let before = [33.0 / 28.0, 33.0 / 28.0, 1.0582];
    assert_ratios(15_000_000, [before, [1.25; 3]]);
}
