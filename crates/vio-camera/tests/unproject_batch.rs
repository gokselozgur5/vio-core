use vio_camera::{CameraModel, Pinhole};
use vio_math::{Vec3, VioError};

#[test]
fn keeps_input_order_and_reports_each_invalid_pixel() {
    let camera = Pinhole::<f64>::new(120.0, 95.0, 32.0, 24.0).unwrap();
    let pixels = [[32.0, 24.0], [f64::NAN, 24.0], [92.0, -14.0]];
    let mut rays = [Ok(Vec3::from_rows([[0.0]; 3])); 3];

    assert_eq!(camera.unproject_batch(&pixels, &mut rays), Ok(()));

    assert_eq!(rays[0], camera.unproject(&pixels[0]));
    assert_eq!(rays[1], Err(VioError::NonFiniteInput));
    assert_eq!(rays[2], camera.unproject(&pixels[2]));
}
