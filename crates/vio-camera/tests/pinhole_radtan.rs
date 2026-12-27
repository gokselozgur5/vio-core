use vio_camera::{CameraModel, Pinhole, PinholeRadTan, RadTan};
use vio_math::Vec3;

fn model(intrinsics: [f64; 4], distortion: [f64; 4]) -> PinholeRadTan<f64> {
    let [fx, fy, cx, cy] = intrinsics;
    PinholeRadTan::new(
        Pinhole::new(fx, fy, cx, cy).unwrap(),
        RadTan::new(distortion).unwrap(),
    )
}

fn euroc() -> PinholeRadTan<f64> {
    model(
        [458.654, 457.296, 367.215, 248.375],
        [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05],
    )
}

fn assert_near(actual: &[f64], expected: &[f64], tolerance: f64) {
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() <= tolerance, "{a} vs {e}");
    }
}

#[test]
fn zero_distortion_matches_pinhole_with_a_unit_ray() {
    let model = model([100.0, 100.0, 0.0, 0.0], [0.0; 4]);
    let ray = model.unproject(&[100.0, 0.0]).unwrap().into_rows();
    let half = core::f64::consts::FRAC_1_SQRT_2;
    assert_near(ray.as_flattened(), &[half, 0.0, half], 1e-15);
    let point = Vec3::from_rows([[0.3], [-0.2], [2.0]]);
    let pinhole = Pinhole::new(100.0, 100.0, 0.0, 0.0).unwrap();
    assert_eq!(model.project(&point), pinhole.project(&point));
}
