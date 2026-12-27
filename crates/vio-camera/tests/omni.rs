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
    // Independently: 320 + 300 / (1 + 0.8 * sqrt(2)) = 460.754482.
    for (xi, expected) in [(0.8, 460.754482), (0.0, 620.0)] {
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

#[test]
fn fold_limit_above_one_is_kept() {
    assert!(camera(1.5).project(&point(1.0, 0.0, -0.85)).is_ok());
    assert_eq!(
        camera(1.5).project(&point(1.0, 0.0, -1.0)),
        Err(VioError::InvalidProjection)
    );
}

#[test]
fn jacobian_matches_central_differences() {
    let p = [0.4, -0.3, 1.2];
    for xi in [0.8, 0.0] {
        let camera = camera(xi);
        let (_, jacobian) = camera
            .project_with_jacobian(&point(p[0], p[1], p[2]))
            .unwrap();
        let jacobian = jacobian.into_rows();
        for axis in 0..3 {
            let pixel = |step: f64| {
                let mut q = p;
                q[axis] += step;
                camera.project(&point(q[0], q[1], q[2])).unwrap()
            };
            let (plus, minus) = (pixel(1e-6), pixel(-1e-6));
            for row in 0..2 {
                let numeric = (plus[row] - minus[row]) / 2e-6;
                assert!((jacobian[row][axis] - numeric).abs() < 1e-6);
            }
        }
    }
}

#[test]
fn underflowed_norm_is_refused() {
    assert_eq!(
        camera(0.8).project(&point(1e-200, 0.0, 1e-200)),
        Err(VioError::InvalidProjection)
    );
}

#[test]
fn unequal_focal_lengths_scale_their_own_axis() {
    let camera = OmniCamera::new([300.0, 200.0, 320.0, 240.0], 0.8).unwrap();
    // d = 3 and z + xi * d = 4.4 for the point (1, 2, 2).
    let pixel = camera.project(&point(1.0, 2.0, 2.0)).unwrap();
    assert!((pixel[0] - (320.0 + 300.0 / 4.4)).abs() < 1e-9);
    assert!((pixel[1] - (240.0 + 400.0 / 4.4)).abs() < 1e-9);
    let ray = camera.unproject(&pixel).unwrap().into_rows();
    for (axis, expected) in [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0].into_iter().enumerate() {
        assert!((ray[axis][0] - expected).abs() < 1e-9);
    }
    let (_, jacobian) = camera.project_with_jacobian(&point(1.0, 2.0, 2.0)).unwrap();
    let step = 1e-6;
    let plus = camera.project(&point(1.0, 2.0 + step, 2.0)).unwrap();
    let minus = camera.project(&point(1.0, 2.0 - step, 2.0)).unwrap();
    let numeric = (plus[1] - minus[1]) / (2.0 * step);
    assert!((jacobian.into_rows()[1][1] - numeric).abs() < 1e-6);
}

#[test]
fn invalid_mirror_parameters_are_typed_errors() {
    let intrinsics = [300.0, 300.0, 320.0, 240.0];
    assert_eq!(
        OmniCamera::new(intrinsics, -0.1),
        Err(VioError::InvalidParameter)
    );
    assert_eq!(
        OmniCamera::new(intrinsics, f64::NAN),
        Err(VioError::NonFiniteInput)
    );
}

#[test]
fn partly_underflowed_norm_is_refused() {
    let camera = camera(0.8);
    assert_eq!(
        camera.project(&point(1.6e-162, 0.0, 1.6e-162)),
        Err(VioError::InvalidProjection)
    );
    let expected = camera.project(&point(1.0, 0.0, 1.0)).unwrap();
    let small = camera.project(&point(1e-150, 0.0, 1e-150)).unwrap();
    assert!((small[0] - expected[0]).abs() < 1e-9);
}

#[test]
fn partly_underflowed_norm_is_refused_in_f32() {
    let camera = OmniCamera::<f32>::new([300.0, 300.0, 320.0, 240.0], 0.8).unwrap();
    let diagonal = |s: f32| Vec3::from_rows([[s], [0.0], [s]]);
    assert_eq!(
        camera.project(&diagonal(3e-23)),
        Err(VioError::InvalidProjection)
    );
    let expected = camera.project(&diagonal(1.0)).unwrap();
    let small = camera.project(&diagonal(1e-18)).unwrap();
    assert!((small[0] - expected[0]).abs() < 1e-3);
}

#[test]
fn large_finite_point_projects_with_zero_alpha() {
    let camera = OmniCamera::new([1.0, 1.0, 0.0, 0.0], 0.8).unwrap();
    let large = point(6e153, 0.0, 6e153);
    // Independently: 6 / (6 + 0.8 * sqrt(72)) = 0.469182.
    let pixel = camera.project(&large).unwrap();
    assert!((pixel[0] - 0.469182).abs() < 1e-6 && pixel[1] == 0.0);
    let (with_jacobian, _) = camera.project_with_jacobian(&large).unwrap();
    assert_eq!(with_jacobian, pixel);
}

#[test]
fn large_point_jacobian_scales_inversely_with_distance() {
    let camera = OmniCamera::new([1.0, 1.0, 0.0, 0.0], 0.8).unwrap();
    let (_, near) = camera.project_with_jacobian(&point(1.0, 0.0, 1.0)).unwrap();
    let (_, far) = camera
        .project_with_jacobian(&point(8e153, 0.0, 8e153))
        .unwrap();
    let (near, far) = (near.into_rows(), far.into_rows());
    // Independently: -(0.8 / sqrt(2) + 1) / (1 + 0.8 * sqrt(2))^2 = -0.344656.
    assert!((far[0][2] * 8e153 + 0.344656).abs() < 1e-6);
    for (far, near) in far.iter().flatten().zip(near.iter().flatten()) {
        assert!((far * 8e153 - near).abs() < 1e-12);
    }
}
