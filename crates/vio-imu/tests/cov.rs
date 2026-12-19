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
    for (axis, variance) in [(0, 4.0), (2, 1.0)] {
        let column = core::array::from_fn::<_, 9, _>(|i| match i {
            i if i == 3 + axis => 0.5,
            i if i == 6 + axis => 0.125,
            _ => 0.0,
        });
        for (i, row) in expected.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value += variance * column[i] * column[j];
            }
        }
    }
    assert_eq!(matrix.into_rows(), expected);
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
