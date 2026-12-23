use vio_camera::Pinhole;
use vio_math::Vec3;

#[test]
fn crop_and_nonuniform_resize_preserve_corresponding_pixel_centers() {
    let camera = Pinhole::<f64>::new(80.0, 48.0, 40.0, 18.0).unwrap();
    let point = Vec3::from_rows([[1.0], [1.0], [4.0]]);
    assert_eq!(camera.project(&point), Ok([60.0, 30.0]));
    let derived = camera
        .crop_resize([90, 66], [10, 6], [80, 60], [160, 30])
        .unwrap();
    assert_eq!(derived.intrinsics(), [160.0, 24.0, 60.5, 5.75]);
    assert_eq!(derived.project(&point), Ok([100.5, 11.75]));

    let camera = Pinhole::<f32>::new(80.0, 48.0, 40.0, 18.0).unwrap();
    let point = Vec3::from_rows([[1.0], [1.0], [4.0]]);
    assert_eq!(camera.project(&point), Ok([60.0, 30.0]));
    let derived = camera
        .crop_resize([90, 66], [10, 6], [80, 60], [160, 30])
        .unwrap();
    assert_eq!(derived.project(&point), Ok([100.5, 11.75]));
}

#[test]
fn identity_resize_preserves_subpixel_intrinsics() {
    let camera = Pinhole::<f32>::new(80.0, 48.0, 1.0e-20, -1.0e-20).unwrap();
    assert_eq!(
        camera.crop_resize([90, 66], [0, 0], [90, 66], [90, 66]),
        Ok(camera)
    );
}

#[test]
fn wide_crop_origins_retain_f64_pixel_precision() {
    let camera = Pinhole::<f64>::new(80.0, 48.0, 16_777_218.0, 1.0).unwrap();
    let derived = camera
        .crop_resize([u32::MAX, 1], [16_777_217, 0], [1, 1], [1, 1])
        .unwrap();
    assert_eq!(derived.intrinsics(), [80.0, 48.0, 1.0, 1.0]);
}
