use vio_imu::{ImuNoise, MotionIntegrator, MotionSample};
use vio_math::Vec3;

fn vector(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

/// Samples from time zero at the given rate, from functions of time in seconds.
fn sampled(
    hz: i64,
    count: i64,
    rate: impl Fn(f64) -> f64,
    force: impl Fn(f64) -> f64,
) -> Vec<MotionSample> {
    (0..=count)
        .map(|index| {
            let timestamp_ns = index * (1_000_000_000 / hz);
            let t = timestamp_ns as f64 * 1e-9;
            MotionSample {
                timestamp_ns,
                angular_velocity: vector([0.0, 0.0, rate(t)]),
                acceleration: vector([force(t), 0.0, 0.0]),
            }
        })
        .collect()
}

fn integrated(samples: &[MotionSample]) -> MotionIntegrator {
    let mut motion = MotionIntegrator::new(vector([0.0; 3]), vector([0.0; 3])).unwrap();
    motion.integrate(samples).unwrap();
    motion
}

#[test]
fn linear_inputs_match_the_exact_increments() {
    let turn = integrated(&sampled(200, 20, |t| 10.0 * t, |_| 0.0)).delta();
    let [_, _, [angle]] = turn.rotation.log().into_rows();
    assert!((angle - 0.05).abs() < 1e-12, "angle {angle}");

    let push = integrated(&sampled(200, 20, |_| 0.0, |t| 10.0 * t)).delta();
    let [[velocity], _, _] = push.velocity.into_rows();
    let [[position], _, _] = push.position.into_rows();
    assert!((velocity - 0.05).abs() < 1e-12, "velocity {velocity}");
    assert!((position - 0.01 / 6.0).abs() < 3e-6, "position {position}");
}

#[test]
fn angle_error_falls_at_second_order() {
    let error = |hz| {
        let samples = sampled(hz, hz, |t| (4.0 * t).cos(), |_| 0.0);
        let [_, _, [angle]] = integrated(&samples).delta().rotation.log().into_rows();
        (angle - 4.0_f64.sin() / 4.0).abs()
    };
    let (coarse, fine) = (error(200), error(400));
    assert!(fine <= 0.3 * coarse, "{fine} against {coarse}");
}

/// Seeded standard normal draws from SplitMix64 and the Box-Muller transform.
fn normal(state: &mut u64) -> f64 {
    let mut uniform = || {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = *state;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (((x ^ (x >> 31)) >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let (radius, turn) = (uniform(), uniform());
    (-2.0 * radius.ln()).sqrt() * (core::f64::consts::TAU * turn).cos()
}

#[test]
fn covariance_matches_noisy_replays() {
    const REPLAYS: usize = 20_000;
    // EuRoC densities, as squared density times the 200 Hz sample rate.
    let sigma = [1.7e-4, 2.0e-3].map(|density: f64| density * 200.0_f64.sqrt());
    let variances = core::array::from_fn(|i| sigma[i / 3] * sigma[i / 3]);
    let noise = ImuNoise::<f64>::diagonal(variances).unwrap();
    let samples = sampled(200, 20, |t| 0.9 * (2.0 * t).cos(), |t| 1.0 + 10.0 * t);
    let zero = vector([0.0; 3]);
    let mut nominal = MotionIntegrator::with_noise(zero, zero, noise).unwrap();
    nominal.integrate(&samples).unwrap();
    let delta = nominal.delta();
    let inverse = delta.rotation.inverse();

    let mut state = 254;
    let mut sum = [[0.0; 9]; 9];
    let mut noisy = samples.clone();
    for _ in 0..REPLAYS {
        for (noisy, sample) in noisy.iter_mut().zip(&samples) {
            let mut perturb = |value: Vec3<f64>, sigma: f64| {
                vector(value.into_rows().map(|[x]| x + sigma * normal(&mut state)))
            };
            noisy.angular_velocity = perturb(sample.angular_velocity, sigma[0]);
            noisy.acceleration = perturb(sample.acceleration, sigma[1]);
        }
        let replay = integrated(&noisy).delta();
        let angle = inverse.compose(&replay.rotation).unwrap().log();
        let mut error = [0.0; 9];
        for i in 0..3 {
            error[i] = angle.into_rows()[i][0];
            error[3 + i] = replay.velocity.into_rows()[i][0] - delta.velocity.into_rows()[i][0];
            error[6 + i] = replay.position.into_rows()[i][0] - delta.position.into_rows()[i][0];
        }
        for (row, left) in sum.iter_mut().zip(error) {
            for (entry, right) in row.iter_mut().zip(error) {
                *entry += left * right / REPLAYS as f64;
            }
        }
    }

    let expected = nominal.covariance().matrix().into_rows();
    for i in 0..9 {
        for j in 0..9 {
            let scale = (expected[i][i] * expected[j][j]).sqrt();
            let error = (sum[i][j] - expected[i][j]).abs() / scale;
            assert!(error < 0.05, "entry ({i}, {j}) is off by {error}");
        }
    }
}
