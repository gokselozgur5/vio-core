use vio_camera::{CameraModel, DoubleSphere};
use vio_math::{Vec3, VioError};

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
fn off_axis_rays_round_trip_and_match_derivatives() {
    let model = DoubleSphere::new([300.0, 240.0, 320.0, 200.0], -0.2, 0.6).unwrap();
    let h = 1e-6;
    for point in [[0.35, -0.55, 1.1], [0.4, -0.3, -0.2], [-0.8, 0.5, 0.9]] {
        let [x, y, z] = point;
        let pixel = CameraModel::project(&model, &ray(x, y, z)).unwrap();
        let recovered = CameraModel::unproject(&model, &pixel).unwrap();
        let norm = x.hypot(y).hypot(z);
        assert_close(
            recovered.into_rows().map(|[v]| v),
            [x / norm, y / norm, z / norm],
            1e-12,
        );
        assert_close(model.project(&recovered).unwrap(), pixel, 1e-10);
        let (_, jacobian) = model.project_with_jacobian(&ray(x, y, z)).unwrap();
        let [du, dv] = jacobian.into_rows();
        for column in 0..3 {
            let (mut plus, mut minus) = (point, point);
            plus[column] += h;
            minus[column] -= h;
            let plus = model.project(&ray(plus[0], plus[1], plus[2])).unwrap();
            let minus = model.project(&ray(minus[0], minus[1], minus[2])).unwrap();
            let numerical = core::array::from_fn(|i| (plus[i] - minus[i]) / (2.0 * h));
            assert_close(numerical, [du[column], dv[column]], 1e-6);
        }
    }
}

#[test]
fn rejects_invalid_sqrt_domains_and_singular_denominators() {
    let wide = DoubleSphere::new([1.0, 1.0, 0.0, 0.0], -0.2, 0.6).unwrap();
    assert_eq!(wide.unproject(&[3.0, 0.0]), Err(VioError::InvalidParameter));
    let inverted = DoubleSphere::new([1.0, 1.0, 0.0, 0.0], 2.0, 0.0).unwrap();
    assert_eq!(
        inverted.unproject(&[2.0, 0.0]),
        Err(VioError::InvalidParameter)
    );
    let unified = DoubleSphere::new([1.0, 1.0, 0.0, 0.0], -1.0, 0.0).unwrap();
    assert_eq!(
        unified.project(&ray(0.0, 0.0, 1.0)),
        Err(VioError::SingularMatrix)
    );
    assert_eq!(
        unified.project_with_jacobian(&ray(0.0, 0.0, 1.0)),
        Err(VioError::SingularMatrix)
    );
}

#[test]
fn partly_underflowed_norm_is_refused() {
    let camera = DoubleSphere::new([300.0, 300.0, 320.0, 240.0], 0.8, 0.6).unwrap();
    assert_eq!(
        camera.project(&ray(1.6e-162, 0.0, 1.6e-162)),
        Err(VioError::InvalidProjection)
    );
    let expected = camera.project(&ray(1.0, 0.0, 1.0)).unwrap();
    let small = camera.project(&ray(1e-150, 0.0, 1e-150)).unwrap();
    assert!((small[0] - expected[0]).abs() < 1e-9);
}

#[test]
fn partly_underflowed_norm_is_refused_in_f32() {
    let camera = DoubleSphere::<f32>::new([300.0, 300.0, 320.0, 240.0], 0.8, 0.6).unwrap();
    let diagonal = |s: f32| Vec3::from_rows([[s], [0.0], [s]]);
    assert_eq!(
        camera.project(&diagonal(3e-23)),
        Err(VioError::InvalidProjection)
    );
    let expected = camera.project(&diagonal(1.0)).unwrap();
    let small = camera.project(&diagonal(1e-18)).unwrap();
    assert!((small[0] - expected[0]).abs() < 1e-3);
}
