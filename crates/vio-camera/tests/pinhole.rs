use vio_camera::{CameraModel, Pinhole};
use vio_math::{Vec3, VioError};

#[test]
fn optical_center_recovers_principal_axis_at_shallow_depth() {
    let camera = Pinhole::<f64>::new(120.0, 95.0, 32.0, 24.0).unwrap();
    let center = [32.0, 24.0];
    let axis = CameraModel::unproject(&camera, &center).unwrap();
    assert_eq!(axis.into_rows(), [[0.0], [0.0], [1.0]]);
    let shallow_point = Vec3::from_rows([[0.0], [0.0], [f64::MIN_POSITIVE]]);
    assert_eq!(CameraModel::project(&camera, &shallow_point), Ok(center));
}

#[test]
fn off_axis_ray_round_trips_in_f64() {
    let camera = Pinhole::<f64>::new(121.5, 95.25, 32.5, 24.25).unwrap();
    let point = Vec3::from_rows([[0.7], [-0.4], [2.3]]);
    let pixel = camera.project(&point).unwrap();
    let ray = camera.unproject(&pixel).unwrap();
    let [[x], [y], [z]] = ray.into_rows();
    assert!((x - 0.7 / 2.3).abs() < 1e-12);
    assert!((y + 0.4 / 2.3).abs() < 1e-12);
    assert_eq!(z, 1.0);
    for (actual, expected) in camera.project(&ray).unwrap().into_iter().zip(pixel) {
        assert!((actual - expected).abs() < 1e-10);
    }
}

#[test]
fn off_axis_ray_round_trips_in_f32() {
    let camera = Pinhole::<f32>::new(128.0, 96.0, 32.0, 24.0).unwrap();
    let point = Vec3::from_rows([[1.0], [-2.0], [4.0]]);
    let pixel = camera.project(&point).unwrap();
    assert_eq!(pixel, [64.0, -24.0]);
    let ray = camera.unproject(&pixel).unwrap();
    assert_eq!(ray.into_rows(), [[0.25], [-0.5], [1.0]]);
    assert_eq!(camera.project(&ray), Ok(pixel));
}
