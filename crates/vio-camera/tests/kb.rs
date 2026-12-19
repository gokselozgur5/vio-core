use vio_camera::{CameraModel, KannalaBrandt};
use vio_math::Vec3;

fn ray(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::from_rows([[x], [y], [z]])
}

fn assert_close<const N: usize>(actual: [f64; N], expected: [f64; N], tolerance: f64) {
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} vs {expected}"
        );
    }
}

#[test]
fn equidistant_limit_at_wide_angles() {
    let model = KannalaBrandt::new([300.0, 240.0, 320.0, 200.0], [0.0; 4], 2.4).unwrap();
    let theta: f64 = 2.1;
    let point = ray(0.6 * theta.sin(), -0.8 * theta.sin(), theta.cos());
    let pixel = CameraModel::project(&model, &point).unwrap();
    assert_close(pixel, [320.0 + 180.0 * theta, 200.0 - 192.0 * theta], 1e-12);
    assert_close(
        CameraModel::unproject(&model, &pixel)
            .unwrap()
            .into_rows()
            .map(|[v]| v),
        point.into_rows().map(|[v]| v),
        1e-14,
    );
}
