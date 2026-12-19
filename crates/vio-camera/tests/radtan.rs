use vio_camera::{Pinhole, RadTan};
use vio_math::Vec3;

fn assert_near(actual: [f64; 2], expected: [f64; 2], tolerance: f64) {
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} vs {expected}"
        );
    }
}

#[test]
fn radial_only_matches_known_coordinates() {
    let model = RadTan::new([0.5, 0.25, 0.0, 0.0]).unwrap();
    // At radius 1/2 the radial factor is 1 + 1/8 + 1/64.
    let distorted = [0.5703125, 0.0];
    assert_eq!(model.distort([0.5, 0.0]), Ok(distorted));
    assert_near(model.undistort(distorted).unwrap(), [0.5, 0.0], 1e-14);
}

#[test]
fn asymmetric_tangential_distortion_matches_known_coordinates() {
    let model = RadTan::new([0.0, 0.0, 0.125, -0.0625]).unwrap();
    // The tangential offsets at (1/2, -1/4) are (-21/256, 9/128).
    let distorted = [0.41796875, -0.1796875];
    assert_eq!(model.distort([0.5, -0.25]), Ok(distorted));
    assert_near(model.undistort(distorted).unwrap(), [0.5, -0.25], 1e-14);
}

#[test]
fn corner_pixel_round_trips_through_pinhole_and_distortion() {
    let camera = Pinhole::new(420.0, 400.0, 320.0, 240.0).unwrap();
    let model = RadTan::new([0.12, -0.02, 0.003, -0.005]).unwrap();
    let corner = [639.0, 479.0];
    let [[xd], [yd], [_]] = camera.unproject(&corner).unwrap().into_rows();
    let normalized = model.undistort([xd, yd]).unwrap();
    let [x, y] = model.distort(normalized).unwrap();
    let pixel = camera.project(&Vec3::from_rows([[x], [y], [1.0]])).unwrap();
    assert_near(pixel, corner, 1e-10);
}
