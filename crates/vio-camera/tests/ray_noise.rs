use vio_camera::BearingJacobian;
use vio_math::{Matrix, Vec3};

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
