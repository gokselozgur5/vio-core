use vio_imu::{ImuNoise, MotionCovariance, MotionIntegrator, MotionSample};
use vio_math::{Matrix, Vec3, VioError};

#[test]
fn rank_deficient_anisotropic_noise_stays_symmetric() {
    let noise = ImuNoise::<f32>::diagonal([0.0, 0.0, 0.0, 4.0, 0.0, 1.0]).unwrap();
    let samples = [0, 500_000_000].map(|timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: Vec3::zeros(),
        acceleration: Vec3::zeros(),
    });
    let mut integrator = MotionIntegrator::with_noise(Vec3::zeros(), Vec3::zeros(), noise).unwrap();
    integrator.integrate(&samples).unwrap();
    let matrix = integrator.covariance().matrix();
    assert_eq!(matrix, matrix.transpose());

    // The two rank-one contributions leave seven independent null directions.
    let mut expected = [[0.0; 9]; 9];
    // Both boundary samples add the same column with independent noise.
    for (axis, variance) in [(0, 4.0), (2, 1.0), (0, 4.0), (2, 1.0)] {
        let column = core::array::from_fn::<_, 9, _>(|i| match i {
            i if i == 3 + axis => 0.25,
            i if i == 6 + axis => 0.0625,
            _ => 0.0,
        });
        for (i, row) in expected.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value += variance * column[i] * column[j];
            }
        }
    }
    for (actual, expected) in matrix
        .into_rows()
        .iter()
        .flatten()
        .zip(expected.iter().flatten())
    {
        assert!((actual - expected).abs() <= f32::EPSILON);
    }
    integrator.reset();
    assert_eq!(integrator.covariance(), MotionCovariance::zero());
    integrator.integrate(&samples).unwrap();
    assert_eq!(integrator.covariance().matrix(), matrix);
}

#[test]
fn invalid_noise_is_rejected() {
    assert_eq!(
        ImuNoise::<f64>::diagonal([-1.0; 6]).unwrap_err(),
        VioError::InvalidParameter
    );
    assert_eq!(
        ImuNoise::<f64>::diagonal([f64::NAN; 6]).unwrap_err(),
        VioError::NonFiniteInput
    );
    let mut rows = Matrix::<f64, 6, 6>::identity().into_rows();
    rows[0][3] = 2.0;
    assert_eq!(
        ImuNoise::new(Matrix::from_rows(rows)).unwrap_err(),
        VioError::InvalidParameter
    );
    rows[3][0] = 2.0;
    assert_eq!(
        ImuNoise::new(Matrix::from_rows(rows)).unwrap_err(),
        VioError::InvalidParameter
    );
}

#[test]
fn unequal_steps_match_dense_reference() {
    let mut q = Matrix::<f64, 6, 6>::identity().into_rows();
    q[3][3] = 4.0;
    (q[0][4], q[4][0]) = (0.5, 0.5);
    let q = Matrix::from_rows(q);
    let noise = ImuNoise::new(q).unwrap();
    let theta = core::f64::consts::FRAC_PI_2;
    let mut samples = [0, 250_000_000, 750_000_000].map(|timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: Vec3::zeros(),
        acceleration: Vec3::from_rows([[2.0], [0.0], [0.0]]),
    });
    samples[0].angular_velocity = Vec3::from_rows([[0.0], [0.0], [theta * 8.0]]);
    let mut integrator = MotionIntegrator::with_noise(Vec3::zeros(), Vec3::zeros(), noise).unwrap();
    integrator.integrate(&samples).unwrap();

    // Noise Jacobians of the start and end samples of the turning interval.
    let mut start = Matrix::<f64, 9, 6>::zeros().into_rows();
    let k = 0.125 / theta;
    (start[0][0], start[0][1], start[1][0], start[1][1]) = (k, k, -k, k);
    (start[2][2], start[3][2]) = (0.125, -0.03125);
    (start[5][0], start[5][1]) = (k / 4.0, -k / 4.0);
    (start[6][2], start[8][0], start[8][1]) = (-0.00390625, k / 32.0, -k / 32.0);
    let mut end = start;
    for i in 0..3 {
        start[3 + i][3 + i] = 0.125;
        start[6 + i][3 + i] = 0.015625;
    }
    (end[3][4], end[4][3], end[5][5]) = (-0.125, 0.125, 0.125);
    (end[6][4], end[7][3], end[8][5]) = (-0.015625, 0.015625, 0.015625);
    // Both samples of the second interval have the same Jacobian.
    let mut last = Matrix::<f64, 9, 6>::zeros().into_rows();
    for (i, row) in last.iter_mut().enumerate().take(3) {
        row[i] = 0.25;
    }
    (last[3][2], last[5][1], last[6][2], last[8][1]) = (-0.125, -0.125, -0.03125, -0.03125);
    (last[3][4], last[4][3], last[5][5]) = (-0.25, 0.25, 0.25);
    (last[6][4], last[7][3], last[8][5]) = (-0.0625, 0.0625, 0.0625);
    let mut f = Matrix::<f64, 9, 9>::identity().into_rows();
    for i in 0..3 {
        f[6 + i][3 + i] = 0.5;
    }
    (f[3][2], f[5][1], f[6][2], f[8][1]) = (-1.0, -1.0, -0.25, -0.25);
    let gram = |g: Matrix<f64, 9, 6>| {
        let weighted = g.checked_mul(&q).unwrap();
        weighted.checked_mul(&g.transpose()).unwrap().into_rows()
    };
    let transport = Matrix::from_rows(f);
    let carry = |g| transport.checked_mul(&Matrix::from_rows(g)).unwrap();
    // The middle sample enters through both intervals.
    let mut middle = carry(end).into_rows();
    for (row, added) in middle.iter_mut().zip(last) {
        for (entry, added) in row.iter_mut().zip(added) {
            *entry += added;
        }
    }
    let parts = [
        gram(carry(start)),
        gram(Matrix::from_rows(middle)),
        gram(Matrix::from_rows(last)),
    ];
    let actual = integrator.covariance().matrix().into_rows();
    for (i, row) in actual.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let expected: f64 = parts.iter().map(|part| part[i][j]).sum();
            assert!((value - expected).abs() < 1e-12, "entry ({i}, {j})");
        }
    }
}

#[test]
fn zero_noise_stays_zero_through_motion() {
    let noise = ImuNoise::<f64>::diagonal([0.0; 6]).unwrap();
    let samples = [0, 250_000_000, 750_000_000].map(|timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: Vec3::from_rows([[0.3], [-0.4], [0.1]]),
        acceleration: Vec3::from_rows([[1.0], [2.0], [3.0]]),
    });
    let mut integrator = MotionIntegrator::with_noise(Vec3::zeros(), Vec3::zeros(), noise).unwrap();
    integrator.integrate(&samples).unwrap();
    assert_eq!(integrator.covariance(), MotionCovariance::zero());
}

#[test]
fn invalid_later_intervals_roll_back_motion_and_uncertainty() {
    let noise = ImuNoise::<f64>::diagonal([1.0; 6]).unwrap();
    let mut samples = [0, 250_000_000, 750_000_000].map(|timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: Vec3::zeros(),
        acceleration: Vec3::from_rows([[1.0], [0.0], [0.0]]),
    });
    let mut integrator = MotionIntegrator::with_noise(Vec3::zeros(), Vec3::zeros(), noise).unwrap();
    let original = integrator.delta();
    samples[1].acceleration = Vec3::from_rows([[f64::NAN], [0.0], [0.0]]);
    assert_eq!(
        integrator.integrate(&samples),
        Err(VioError::NonFiniteInput)
    );
    samples[1].acceleration = samples[0].acceleration;
    let end = samples[2];
    samples[2].timestamp_ns = samples[1].timestamp_ns;
    assert_eq!(
        integrator.integrate(&samples),
        Err(VioError::NonMonotonicTimestamp)
    );
    assert_eq!(integrator.delta(), original);
    assert_eq!(integrator.covariance(), MotionCovariance::zero());
    samples[2] = end;
    integrator.integrate(&samples).unwrap();
}

#[test]
fn noise_validation_accounts_for_different_axis_scales() {
    let mut rows = Matrix::<f64, 6, 6>::identity().into_rows();
    rows[1][1] = -1e-20;
    assert_eq!(
        ImuNoise::new(Matrix::from_rows(rows)).unwrap_err(),
        VioError::InvalidParameter
    );
    rows[1][1] = 1e-20;
    rows[2][2] = 1e-20;
    rows[1][2] = 2e-20;
    rows[2][1] = 2e-20;
    assert_eq!(
        ImuNoise::new(Matrix::from_rows(rows)).unwrap_err(),
        VioError::InvalidParameter
    );
    rows[1][2] = 1e-20;
    rows[2][1] = 1e-20;
    ImuNoise::new(Matrix::from_rows(rows)).unwrap();
}
