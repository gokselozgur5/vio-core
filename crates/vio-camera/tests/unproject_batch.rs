use vio_camera::{CameraModel, DoubleSphere, Pinhole};
use vio_math::{Vec3, VioError};

#[test]
fn keeps_input_order_and_reports_each_invalid_pixel() {
    let camera = Pinhole::<f64>::new(120.0, 95.0, 32.0, 24.0).unwrap();
    let pixels = [[32.0, 24.0], [f64::NAN, 24.0], [92.0, -14.0]];
    let mut rays = [Ok(Vec3::from_rows([[0.0]; 3])); 3];

    assert_eq!(camera.unproject_batch(&pixels, &mut rays), Ok(()));

    assert_eq!(rays[0], CameraModel::unproject(&camera, &pixels[0]));
    assert_eq!(rays[1], Err(VioError::NonFiniteInput));
    assert_eq!(rays[2], CameraModel::unproject(&camera, &pixels[2]));
}

#[test]
fn short_output_is_rejected_before_any_ray_is_written() {
    let camera = Pinhole::<f64>::new(120.0, 95.0, 32.0, 24.0).unwrap();
    let pixels = [[32.0, 24.0], [f64::NAN, 24.0], [92.0, -14.0]];
    let untouched = Ok(Vec3::from_rows([[7.0]; 3]));
    let mut rays = [untouched; 2];

    assert_eq!(
        camera.unproject_batch(&pixels, &mut rays),
        Err(VioError::InvalidParameter)
    );
    assert_eq!(rays, [untouched; 2]);
}

#[test]
fn boundary_pixels_match_scalar_calls_and_spare_slots_stay_unchanged() {
    let camera = DoubleSphere::<f64>::new([1.0, 1.0, 0.0, 0.0], -0.2, 0.6).unwrap();
    // The invertible domain ends at a squared normalized radius of five.
    let pixels = [[0.0, 0.0], [2.236, 0.0], [3.0, 0.0], [0.0, -2.236]];
    let untouched = Ok(Vec3::from_rows([[7.0]; 3]));
    let mut rays = [untouched; 5];

    camera.unproject_batch(&pixels, &mut rays).unwrap();

    for (ray, pixel) in rays.iter().zip(&pixels) {
        assert_eq!(*ray, camera.unproject(pixel));
    }
    assert!(rays[1].is_ok() && rays[3].is_ok());
    assert_eq!(rays[2], Err(VioError::InvalidParameter));
    assert_eq!(rays[4], untouched);
}

#[test]
fn pinhole_trait_returns_a_unit_ray() {
    let camera = Pinhole::<f64>::new(100.0, 100.0, 0.0, 0.0).unwrap();

    for pixel in [[100.0, 60.0], [-1e300, 1e300]] {
        let ray = CameraModel::unproject(&camera, &pixel).unwrap();
        let [[x], [y], [z]] = ray.into_rows();

        assert!(((x * x + y * y + z * z).sqrt() - 1.0).abs() < 1e-12);
    }
}
