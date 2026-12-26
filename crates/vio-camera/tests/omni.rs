use vio_camera::OmniCamera;
use vio_math::{Vec3, VioError};

fn camera(xi: f64) -> OmniCamera<f64> {
    OmniCamera::new([300.0, 300.0, 320.0, 240.0], xi).unwrap()
}

fn point(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::from_rows([[x], [y], [z]])
}

#[test]
fn projection_matches_independent_points_and_inverts() {
    for (xi, expected) in [(0.8, 460.7491), (0.0, 620.0)] {
        let camera = camera(xi);
        let [u, v] = camera.project(&point(1.0, 0.0, 1.0)).unwrap();
        assert!((u - expected).abs() < 1e-3 && (v - 240.0).abs() < 1e-12);
        let p = [0.4, -0.3, 1.2];
        let pixel = camera.project(&point(p[0], p[1], p[2])).unwrap();
        let ray = camera.unproject(&pixel).unwrap().into_rows();
        for axis in 0..3 {
            assert!((ray[axis][0] - p[axis] / 1.3).abs() < 1e-9);
        }
    }
}

#[test]
fn domain_limits_return_errors() {
    assert!(camera(0.8).project(&point(1.0, 0.0, -0.9)).is_ok());
    assert_eq!(
        camera(0.8).project(&point(1.0, 0.0, -2.0)),
        Err(VioError::InvalidProjection)
    );
    // z + xi * d stays positive here, but the pixel would belong to a nearer ray.
    assert_eq!(
        camera(1.5).project(&point(1.0, 0.0, -2.0)),
        Err(VioError::InvalidProjection)
    );
    assert!(camera(1.5).unproject(&[320.0 + 1e6, 240.0]).is_err());
}
