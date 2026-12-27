use vio_imu::{ImuNoise, MotionIntegrator, MotionSample};
use vio_math::{Matrix, Vec3, VioError};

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

fn still(spiked: Option<usize>) -> [MotionSample; 5] {
    core::array::from_fn(|i| MotionSample {
        timestamp_ns: i as i64 * 5_000_000,
        angular_velocity: vector([0.0; 3]),
        acceleration: vector(if spiked == Some(i) {
            [0.0, 0.0, 200.0]
        } else {
            [0.0, 0.0, 9.81]
        }),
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

#[test]
fn inflation_adds_positive_semidefinite_covariance() {
    let covariance = |inflation| {
        let mut motion = integrator();
        motion
            .integrate_saturating(&stream(36.0), inflation)
            .unwrap();
        motion.covariance().matrix().into_rows()
    };
    let (plain, inflated) = (covariance(1.0), covariance(4.0));
    let mut a: [[f64; 9]; 9] =
        core::array::from_fn(|i| core::array::from_fn(|j| inflated[i][j] - plain[i][j]));
    let trace: f64 = (0..9).map(|i| a[i][i]).sum();
    assert!(trace > 0.0);
    // Cholesky elimination with a small shift for the null directions.
    for (i, row) in a.iter_mut().enumerate() {
        row[i] += trace * 1e-12;
    }
    for k in 0..9 {
        assert!(a[k][k] > 0.0, "pivot {k} is {}", a[k][k]);
        for i in k + 1..9 {
            for j in k + 1..9 {
                a[i][j] -= a[i][k] * a[k][j] / a[k][k];
            }
        }
    }
}

#[test]
fn saturation_is_judged_on_the_raw_reading() {
    let mut samples = stream(1.0);
    samples[10].angular_velocity = vector([34.9, 0.0, 0.0]);
    let mut motion = MotionIntegrator::new(vector([-0.2, 0.0, 0.0]), vector([0.0; 3])).unwrap();
    assert_eq!(motion.integrate_saturating(&samples, 4.0), Ok(0));
}

#[test]
fn split_calls_count_the_shared_reading_once() {
    let samples = stream(36.0);
    let mut whole = integrator();
    assert_eq!(whole.integrate_saturating(&samples, 4.0), Ok(1));
    let mut split = integrator();
    assert_eq!(split.integrate_saturating(&samples[..11], 4.0), Ok(1));
    assert_eq!(split.integrate_saturating(&samples[10..], 4.0), Ok(0));
    assert_eq!(split.delta(), whole.delta());
    assert_eq!(split.covariance(), whole.covariance());
}

#[test]
fn accelerometer_reading_is_clamped_along_its_direction() {
    let spiked = |force| {
        let mut samples = stream(1.0);
        samples[10].acceleration = vector(force);
        samples
    };
    let mut clamped = integrator();
    let result = clamped.integrate_saturating(&spiked([300.0, 0.0, 400.0]), 1.0);
    assert_eq!(result, Ok(1));
    let mut limited = integrator();
    limited.integrate(&spiked([96.0, 0.0, 128.0])).unwrap();
    let limited_velocity = limited.delta().velocity.into_rows();
    let clamped_velocity = clamped.delta().velocity.into_rows();
    for ([left], [right]) in clamped_velocity.into_iter().zip(limited_velocity) {
        assert!((left - right).abs() < 1e-12);
    }
}

#[test]
fn bad_inflation_and_bad_samples_stay_errors() {
    let mut motion = integrator();
    for inflation in [0.5, f64::NAN, f64::INFINITY] {
        let result = motion.integrate_saturating(&stream(36.0), inflation);
        assert_eq!(result, Err(VioError::InvalidParameter));
    }
    let result = motion.integrate_saturating(&stream(f64::NAN), 4.0);
    assert_eq!(result, Err(VioError::NonFiniteInput));
    let mut samples = stream(36.0);
    samples[12].timestamp_ns = 0;
    let result = motion.integrate_saturating(&samples, 4.0);
    assert_eq!(result, Err(VioError::NonMonotonicTimestamp));
    assert_eq!(motion.delta(), integrator().delta());
}

#[test]
fn inflation_accepts_singular_f32_noise() {
    // Two fully correlated gyroscope axes, which `ImuNoise::new` accepts.
    let mut rows = [[0.0_f32; 6]; 6];
    (rows[0][0], rows[0][1], rows[1][0], rows[1][1]) = (9.0, 3.0, 3.0, 1.0);
    let noise = ImuNoise::<f32>::new(Matrix::from_rows(rows)).unwrap();
    let zero = Vec3::<f32>::zeros();
    let samples: [MotionSample<f32>; 5] = core::array::from_fn(|i| MotionSample {
        timestamp_ns: i as i64 * 5_000_000,
        angular_velocity: Vec3::from_rows([[if i == 2 { 36.0 } else { 1.0 }], [0.0], [0.0]]),
        acceleration: Vec3::from_rows([[0.0], [0.0], [9.81]]),
    });
    for inflation in [1.0, 1.1, 4.0, 7.3] {
        let mut motion = MotionIntegrator::<f32>::with_noise(zero, zero, noise).unwrap();
        let result = motion.integrate_saturating(&samples, inflation);
        assert_eq!(result, Ok(1), "inflation {inflation}");
    }
}

#[test]
fn only_intervals_with_a_clamped_reading_are_inflated() {
    // Without rotation each rotation variance is a sum over the noise factors.
    for (spiked, count, variance) in [
        (None, 0, 8.75e-9),
        (Some(2), 1, 1.625e-8),
        (Some(0), 1, 1.25e-8),
        (Some(4), 1, 1.25e-8),
    ] {
        let mut motion = integrator();
        let result = motion.integrate_saturating(&still(spiked), 4.0);
        assert_eq!(result, Ok(count), "spike {spiked:?}");
        let rows = motion.covariance().matrix().into_rows();
        for (axis, row) in rows.iter().take(3).enumerate() {
            let actual = row[axis];
            assert!(
                (actual - variance).abs() < 1e-15,
                "spike {spiked:?}, axis {axis}: {actual}"
            );
        }
    }
}

#[test]
fn split_position_does_not_change_the_result() {
    let samples = still(Some(2));
    let mut whole = integrator();
    assert_eq!(whole.integrate_saturating(&samples, 4.0), Ok(1));
    for k in 1..=3 {
        let mut split = integrator();
        let first = split.integrate_saturating(&samples[..=k], 4.0).unwrap();
        let second = split.integrate_saturating(&samples[k..], 4.0).unwrap();
        assert_eq!(first + second, 1, "split at {k}");
        assert_eq!(split.delta(), whole.delta(), "split at {k}");
        assert_eq!(split.covariance(), whole.covariance(), "split at {k}");
    }
}
