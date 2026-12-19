use vio_camera::{CameraModel, KannalaBrandt};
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

#[test]
fn calibrated_asymmetric_rays_round_trip() {
    let model = KannalaBrandt::new(
        [350.0, 280.0, 300.0, 210.0],
        [0.02, -0.003, 0.0004, -0.00002],
        2.4,
    )
    .unwrap();
    for [x, y, z] in [[0.2, -0.7, 1.3], [-0.8, 0.4, -0.5], [1e-9, 2e-9, 1.0]] {
        let pixel = model.project(&ray(x, y, z)).unwrap();
        let recovered = model.unproject(&pixel).unwrap();
        let norm = x.hypot(y).hypot(z);
        assert_close(
            recovered.into_rows().map(|[v]| v),
            [x / norm, y / norm, z / norm],
            1e-14,
        );
        assert_close(model.project(&recovered).unwrap(), pixel, 1e-10);
    }
}

#[test]
fn optical_axis_and_closed_boundary() {
    let limit = core::f64::consts::FRAC_PI_2;
    let model = KannalaBrandt::new([1.0, 2.0, 0.0, 0.0], [0.0; 4], limit).unwrap();
    let (pixel, jacobian) = model.project_with_jacobian(&ray(0.0, 0.0, 2.0)).unwrap();
    assert_eq!(pixel, [0.0, 0.0]);
    assert_eq!(jacobian.into_rows(), [[0.5, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    assert_eq!(model.unproject(&pixel), Ok(ray(0.0, 0.0, 1.0)));
    assert_eq!(model.project(&ray(1.0, 0.0, 0.0)), Ok([limit, 0.0]));
    assert_close(
        model
            .unproject(&[limit, 0.0])
            .unwrap()
            .into_rows()
            .map(|[v]| v),
        [1.0, 0.0, 0.0],
        1e-15,
    );
    assert_eq!(
        model.project(&ray(1.0, 0.0, -1e-10)),
        Err(VioError::InvalidProjection)
    );
    assert_eq!(
        model.unproject(&[limit + 1e-10, 0.0]),
        Err(VioError::InvalidProjection)
    );
    assert_eq!(
        model.project(&ray(0.0, 0.0, -1.0)),
        Err(VioError::InvalidProjection)
    );
}

#[test]
fn derivative_must_stay_positive_between_endpoints() {
    let intrinsics = [1.0_f64, 1.0, 0.0, 0.0];
    assert_eq!(
        KannalaBrandt::new(intrinsics, [-2.0, 1.0, 0.0, 0.0], 1.25),
        Err(VioError::InvalidParameter)
    );
    assert!(KannalaBrandt::new(intrinsics, [-1.0, 1.0, 0.0, 0.0], 1.25).is_ok());
}

#[test]
fn angular_jacobian_matches_camera_frame_differences() {
    let model =
        KannalaBrandt::new([300.0, 240.0, 320.0, 200.0], [0.04, -0.003, 0.0, 0.0], 2.6).unwrap();
    let h = 1e-7;
    for point in [[0.0, 0.0, 2.0], [1e-9, -3e-9, 0.4], [-0.7, 1.2, -0.6]] {
        let [x, y, z] = point;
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
fn projection_is_invariant_under_extreme_ray_scaling() {
    let model = KannalaBrandt::new([1.0, 1.0, 0.0, 0.0], [0.0; 4], 2.5).unwrap();
    let expected = model.project(&ray(2.0, -1.0, 1.0)).unwrap();
    for s in [f64::from_bits(1), f64::MAX / 2.0] {
        assert_close(
            model.project(&ray(2.0 * s, -s, s)).unwrap(),
            expected,
            1e-15,
        );
    }
    assert_eq!(
        model.project(&ray(0.0, 0.0, 0.0)),
        Err(VioError::InvalidProjection)
    );
    assert_eq!(
        model.project(&ray(f64::NAN, 0.0, 1.0)),
        Err(VioError::NonFiniteInput)
    );
    assert_eq!(
        model.unproject(&[0.0, f64::INFINITY]),
        Err(VioError::NonFiniteInput)
    );
}

#[test]
fn single_precision_angular_round_trip() {
    let model =
        KannalaBrandt::new([200.0_f32, 230.0, 100.0, 90.0], [0.02, 0.0, 0.0, 0.0], 2.4).unwrap();
    let point = Vec3::from_rows([[0.6_f32], [-0.8], [-0.2]]);
    let pixel = model.project(&point).unwrap();
    let recovered = model.unproject(&pixel).unwrap();
    let norm = 1.04_f32.sqrt();
    for ([actual], [expected]) in recovered.into_rows().into_iter().zip(point.into_rows()) {
        assert!((actual - expected / norm).abs() < 5e-7);
    }
}

#[test]
fn invalid_calibration_returns_typed_errors() {
    let intrinsics = [1.0_f64, 1.0, 0.0, 0.0];
    for limit in [0.0, -1.0, core::f64::consts::PI] {
        assert_eq!(
            KannalaBrandt::new(intrinsics, [0.0; 4], limit),
            Err(VioError::InvalidParameter)
        );
    }
    assert_eq!(
        KannalaBrandt::new(intrinsics, [f64::NAN; 4], 1.0),
        Err(VioError::NonFiniteInput)
    );
    assert_eq!(
        KannalaBrandt::new([0.0, 1.0, 0.0, 0.0], [0.0; 4], 1.0),
        Err(VioError::InvalidParameter)
    );
}
