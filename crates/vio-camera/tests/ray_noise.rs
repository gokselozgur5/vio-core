use vio_camera::{BearingJacobian, Pinhole, RadTan};
use vio_math::{Matrix, Vec3, VioError};

#[test]
fn correlated_pixel_covariance_is_projected_onto_the_bearing_plane() {
    // Centre pixel of a unit-focal pinhole.
    let ray = BearingJacobian {
        bearing: Vec3::from_rows([[0.0], [0.0], [1.0]]),
        pixel: Matrix::from_rows([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
        intrinsics: Matrix::from_rows([[0.0; 8]; 3]),
    };
    let sigma = Matrix::from_rows([[4.0, 1.0], [1.0, 9.0]]);
    let covariance = ray.bearing_covariance(&sigma).unwrap();
    assert_eq!(
        covariance.into_rows(),
        [[4.0, 1.0, 0.0], [1.0, 9.0, 0.0], [0.0; 3]]
    );
}

#[test]
fn off_axis_covariance_matches_symmetric_sample_perturbations() {
    let distortion = RadTan::new([-0.2, 0.05, 0.001, -0.002]).unwrap();
    let pinhole = Pinhole::new(320.0, 290.0, 320.0, 240.0).unwrap();
    let pixel = [470.0, 130.0];
    let ray = distortion
        .unproject_with_jacobians(&pinhole, &pixel)
        .unwrap();
    let sigma = Matrix::from_rows([[4.0, 1.0], [1.0, 9.0]]);
    let covariance = ray.bearing_covariance(&sigma).unwrap().into_rows();
    // Columns of the lower Cholesky factor of sigma.
    let columns = [[2.0, 0.5], [0.0, 8.75_f64.sqrt()]];
    // Small steps keep the curvature of the camera model below the tolerance.
    let step = 1e-3;
    let differences = columns.map(|[du, dv]| {
        let bearing = |sign: f64| {
            let moved = [pixel[0] + sign * step * du, pixel[1] + sign * step * dv];
            distortion.unproject(&pinhole, &moved).unwrap().into_rows()
        };
        let (plus, minus) = (bearing(1.0), bearing(-1.0));
        std::array::from_fn::<_, 3, _>(|i| (plus[i][0] - minus[i][0]) / (2.0 * step))
    });
    let trace: f64 = (0..3).map(|i| covariance[i][i]).sum();
    for (i, row) in covariance.iter().enumerate() {
        for (j, &actual) in row.iter().enumerate() {
            let sampled: f64 = differences.iter().map(|d| d[i] * d[j]).sum();
            assert!(
                (actual - sampled).abs() < 1e-6 * trace,
                "[{i}][{j}]: {actual} versus {sampled}"
            );
        }
    }
    let b = ray.bearing.into_rows();
    let radial: f64 = (0..9)
        .map(|n| b[n / 3][0] * covariance[n / 3][n % 3] * b[n % 3][0])
        .sum();
    assert!(radial.abs() < 1e-9 * trace, "radial variance {radial}");
}

#[test]
fn invalid_pixel_covariance_is_rejected() {
    let mut ray = BearingJacobian {
        bearing: Vec3::from_rows([[0.0], [0.0], [1.0]]),
        pixel: Matrix::from_rows([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
        intrinsics: Matrix::from_rows([[0.0; 8]; 3]),
    };
    let project =
        |ray: &BearingJacobian<f64>, rows| ray.bearing_covariance(&Matrix::from_rows(rows));
    assert_eq!(
        project(&ray, [[4.0, 1.0], [2.0, 9.0]]),
        Err(VioError::InvalidParameter)
    );
    for bad in [f64::NAN, f64::INFINITY] {
        assert_eq!(
            project(&ray, [[bad, 0.0], [0.0, 1.0]]),
            Err(VioError::NonFiniteInput)
        );
    }
    // Finite inputs whose product overflows.
    ray.pixel = Matrix::from_rows([[1e200, 0.0], [0.0, 1.0], [0.0, 0.0]]);
    assert_eq!(
        project(&ray, [[1.0, 0.0], [0.0, 1.0]]),
        Err(VioError::NonFiniteInput)
    );
}
