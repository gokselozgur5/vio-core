use vio_imu::{MotionIntegrator, MotionSample};
use vio_math::{Matrix, So3, Vec3, VioError};

const LIMIT: f64 = 1e-4;
const DURATION_NS: i64 = 200_000_000;

fn vector(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

fn norm(value: Vec3<f64>) -> f64 {
    let [[x], [y], [z]] = value.into_rows();
    x.hypot(y).hypot(z)
}

fn replay(
    samples: &[MotionSample],
    gyro: Vec3<f64>,
    accel: Vec3<f64>,
) -> Result<MotionIntegrator, VioError> {
    let mut motion = MotionIntegrator::new(gyro, accel)?;
    motion.integrate(samples)?;
    Ok(motion)
}

fn correction_errors(
    samples: &[MotionSample],
    nominal: &MotionIntegrator,
    gyro: Vec3<f64>,
    accel: Vec3<f64>,
) -> Result<[f64; 3], VioError> {
    let (gyro_bias, accel_bias) = nominal.biases();
    let add = |left: Vec3<f64>, right: Vec3<f64>| {
        let left = left.into_rows();
        let right = right.into_rows();
        Vec3::from_rows(core::array::from_fn(|i| [left[i][0] + right[i][0]]))
    };
    let reference = replay(samples, add(gyro_bias, gyro), add(accel_bias, accel))?.delta();
    let delta = nominal.delta();
    let tangent = nominal.rotation_gyro_bias_jacobian().checked_mul(&gyro)?;
    let rotation = delta.rotation.compose(&So3::exp(&tangent)?)?;
    let translation_error =
        |base: Vec3<f64>, expected: Vec3<f64>, jg: Matrix<f64, 3, 3>, ja: Matrix<f64, 3, 3>| {
            let corrected = add(add(base, jg.checked_mul(&gyro)?), ja.checked_mul(&accel)?);
            let negative_expected = Vec3::from_rows(expected.into_rows().map(|[value]| [-value]));
            Ok::<_, VioError>(norm(add(corrected, negative_expected)))
        };
    Ok([
        norm(reference.rotation.inverse().compose(&rotation)?.log()),
        translation_error(
            delta.velocity,
            reference.velocity,
            nominal.velocity_gyro_bias_jacobian(),
            nominal.velocity_accel_bias_jacobian(),
        )?,
        translation_error(
            delta.position,
            reference.position,
            nominal.position_gyro_bias_jacobian(),
            nominal.position_accel_bias_jacobian(),
        )?,
    ])
}

fn check_perturbations(samples: &[MotionSample], nominal: &MotionIntegrator) {
    let zero = [0.0; 3];
    let inputs = [
        (zero, zero),
        ([0.005, -0.004, 0.003], [0.002, 0.001, -0.003]),
        ([0.02, 0.0, 0.0], zero),
        ([0.0, -0.02, 0.0], zero),
        ([0.0, 0.0, 0.02], zero),
        (zero, [-0.02, 0.0, 0.0]),
        (zero, [0.0, 0.02, 0.0]),
        (zero, [0.0, 0.0, -0.02]),
        ([0.012, 0.0, 0.0], [0.0, -0.016, 0.0]),
        ([0.0, -0.012, 0.0], [0.0, 0.0, 0.016]),
        ([0.0, 0.0, 0.016], [-0.012, 0.0, 0.0]),
    ];
    let mut worst = [(0.0, inputs[0]); 3];
    let mut first_failure = None;
    for input @ (gyro, accel) in inputs {
        let errors = correction_errors(samples, nominal, vector(gyro), vector(accel))
            .unwrap_or_else(|error| panic!("gyro and accel changes {input:?}: {error:?}"));
        for (maximum, error) in worst.iter_mut().zip(errors) {
            if !error.is_finite() || error > maximum.0 {
                *maximum = (error, input);
            }
        }
        if !errors.into_iter().all(|error| error < LIMIT) {
            first_failure.get_or_insert((input, errors));
        }
    }
    eprintln!(
        "Worst errors (angle rad, velocity m/s, position m), with gyro and accel changes: {worst:?}"
    );
    assert!(
        first_failure.is_none(),
        "First input exceeding the error bound (gyro and accel changes, errors): {first_failure:?}"
    );
}

#[test]
fn relinearizes_motion_at_zero_specific_force() -> Result<(), VioError> {
    let zero = vector([0.0; 3]);
    let samples = [0, 80_000_000, DURATION_NS].map(|timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: vector([3.0, -2.0, 1.0]),
        acceleration: zero,
    });
    let gyro = vector([0.0, 0.02, 0.0]);
    let nominal = replay(&samples, zero, zero)?;
    let reference = replay(&samples, gyro, zero)?.delta();
    check_perturbations(&samples, &nominal);
    assert_eq!(reference.velocity, zero);
    assert_eq!(reference.position, zero);
    Ok(())
}

#[test]
fn relinearizes_high_jerk_with_irregular_sampling() -> Result<(), VioError> {
    let gyro_bias = vector([0.03, -0.01, 0.02]);
    let accel_bias = vector([-0.10, 0.04, 0.08]);
    let samples: Vec<_> = (0..=40)
        .map(|index| {
            // Alternate 4 ms and 6 ms intervals, ending at 200 ms.
            let timestamp_ns = (index / 2) * (DURATION_NS / 20) + (index % 2) * 4_000_000;
            let rate = match (index / 10) % 3 {
                0 => [8.0, 0.0, 0.0],
                1 => [0.0, -7.0, 0.0],
                _ => [0.0, 0.0, 6.0],
            };
            let force = if index % 2 == 0 {
                [12.0, -4.0, 9.0]
            } else {
                [-8.0, 6.0, -3.0]
            };
            MotionSample {
                timestamp_ns,
                angular_velocity: vector(rate),
                acceleration: vector(force),
            }
        })
        .collect();
    let nominal = replay(&samples, gyro_bias, accel_bias)?;
    check_perturbations(&samples, &nominal);
    Ok(())
}
