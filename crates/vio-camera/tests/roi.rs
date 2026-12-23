use vio_camera::Pinhole;
use vio_math::{Vec3, VioError};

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

#[test]
fn invalid_crops_leave_the_original_calibration_intact() {
    let camera = Pinhole::<f64>::new(80.0, 48.0, 40.0, 18.0).unwrap();
    let invalid = [
        ([90, 66], [11, 6], [80, 60], [160, 30]),
        ([90, 66], [10, 7], [80, 60], [160, 30]),
        ([u32::MAX, 66], [u32::MAX - 1, 0], [2, 60], [160, 30]),
        ([0, 66], [0, 0], [1, 60], [160, 30]),
        ([90, 66], [0, 0], [80, 0], [160, 30]),
        ([90, 66], [0, 0], [80, 60], [0, 30]),
    ];
    for (source, origin, crop, output) in invalid {
        assert_eq!(
            camera.crop_resize(source, origin, crop, output),
            Err(VioError::InvalidParameter)
        );
    }
    assert_eq!(camera.intrinsics(), [80.0, 48.0, 40.0, 18.0]);
    let point = Vec3::from_rows([[1.0], [1.0], [4.0]]);
    assert_eq!(camera.project(&point), Ok([60.0, 30.0]));
}

#[test]
fn wide_crop_origins_retain_f32_pixel_precision() {
    let camera = Pinhole::<f32>::new(2.0, 1.0, 16_777_216.0, 0.0).unwrap();
    let point = Vec3::from_rows([[1.0], [0.0], [1.0]]);
    assert_eq!(camera.project(&point), Ok([16_777_218.0, 0.0]));
    let derived = camera
        .crop_resize([16_777_221, 1], [16_777_217, 0], [4, 1], [8, 1])
        .unwrap();
    assert_eq!(derived.project(&point), Ok([2.5, 0.0]));
}

#[test]
fn wide_resize_uses_the_ratio_of_exact_raster_dimensions() {
    let camera = Pinhole::<f32>::new(16_777_216.0, 1.0, 0.0, 0.0).unwrap();
    let derived = camera
        .crop_resize([16_777_217, 1], [0, 0], [16_777_217, 1], [16_777_216, 1])
        .unwrap();
    assert_eq!(derived.intrinsics()[0], 16_777_215.0);
}
