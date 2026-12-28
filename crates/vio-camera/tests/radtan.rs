use vio_camera::{CameraModel, Pinhole, PinholeRadTan, RadTan};
use vio_math::{Vec3, VioError};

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

#[test]
fn zero_distortion_is_identity_even_when_squaring_would_overflow() {
    let model = RadTan::new([0.0_f32; 4]).unwrap();
    let point = [f32::MAX, -f32::MAX];
    assert_eq!(model.distort(point), Ok(point));
    assert_eq!(model.undistort(point), Ok(point));
}

#[test]
fn rejects_nonfinite_coefficients_coordinates_and_forward_results() {
    use vio_math::VioError::NonFiniteInput;

    assert_eq!(RadTan::new([f64::NAN, 0.0, 0.0, 0.0]), Err(NonFiniteInput));
    let model = RadTan::new([0.5_f64, 0.0, 0.0, 0.0]).unwrap();
    assert_eq!(model.distort([f64::MAX, 0.0]), Err(NonFiniteInput));
    assert_eq!(model.undistort([0.0, f64::INFINITY]), Err(NonFiniteInput));
}

#[test]
fn inverse_rejects_singular_and_ill_conditioned_jacobians() {
    for k2 in [1.0, 1.0 + f64::EPSILON] {
        let model = RadTan::new([-2.0, k2, 0.0, 0.0]).unwrap();
        assert_eq!(
            model.undistort([1.0, 0.0]),
            Err(vio_math::VioError::SingularMatrix)
        );
    }
}

#[test]
fn inverse_rejects_a_singular_jacobian_at_an_exact_root() {
    let model = RadTan::new([0.5_f64, -0.5, 0.0, 0.0]).unwrap();
    let target = [1.0, 0.0];
    assert_eq!(model.distort(target), Ok(target));
    assert_eq!(
        model.distortion_jacobian(target).unwrap().into_rows(),
        [[0.0, 0.0], [0.0, 1.0]]
    );
    assert_eq!(
        model.undistort(target),
        Err(vio_math::VioError::SingularMatrix)
    );
}

#[test]
fn inverse_reports_exhaustion_when_newton_cycles() {
    let model = RadTan::new([-0.5_f64, 0.0, 0.0, 0.0]).unwrap();
    // Newton alternates between x = 1 and x = 0 with y = 0.
    assert_eq!(
        model.undistort([1.0, 0.0]),
        Err(vio_math::VioError::ConvergenceFailure)
    );
}

#[test]
fn distortion_jacobian_matches_central_differences() {
    let model = RadTan::new([0.12, -0.02, 0.003, -0.005]).unwrap();
    let point = [0.76, -0.61];
    let rows = model.distortion_jacobian(point).unwrap().into_rows();
    let step = 1e-6;
    for column in 0..2 {
        let mut plus = point;
        let mut minus = point;
        plus[column] += step;
        minus[column] -= step;
        let plus = model.distort(plus).unwrap();
        let minus = model.distort(minus).unwrap();
        let numerical = core::array::from_fn(|row| (plus[row] - minus[row]) / (2.0 * step));
        assert_near(rows.map(|row| row[column]), numerical, 1e-8);
    }
}

#[test]
fn nonzero_distortion_round_trips_in_f32() {
    let model = RadTan::new([0.12_f32, -0.02, 0.003, -0.005]).unwrap();
    let point = [0.76, -0.61];
    let actual = model.undistort(model.distort(point).unwrap()).unwrap();
    for (actual, expected) in actual.into_iter().zip(point) {
        assert!((actual - expected).abs() < 2e-6);
    }
}

#[test]
fn rejects_rays_past_the_radial_turning_point() {
    let camera = Pinhole::new(100.0_f64, 100.0, 0.0, 0.0).unwrap();
    let lens = RadTan::new([-0.3, 0.0, 0.0, 0.0]).unwrap();
    let ray = |x| Vec3::from_rows([[x], [0.0], [1.0]]);
    assert_near(
        lens.project(&camera, &ray(1.0)).unwrap(),
        [70.0, 0.0],
        1e-12,
    );
    for x in [1.7, 2.0] {
        let refused = Err(VioError::InvalidProjection);
        assert_eq!(lens.project(&camera, &ray(x)), refused);
        let jacobian = PinholeRadTan::new(camera, lens).project_with_jacobian(&ray(x));
        assert_eq!(jacobian.map(|r| r.0), refused);
        let full = lens.project_with_intrinsics(&camera, &ray(x));
        assert_eq!(full.map(|r| r.pixel), refused);
    }
    // Newton reaches the root of this pixel on the far side of the limit.
    assert_eq!(
        lens.unproject(&camera, &[200.0, 0.0]),
        Err(VioError::InvalidProjection)
    );
}

#[test]
fn euroc_coefficients_have_no_turning_point() {
    let camera = Pinhole::new(100.0, 100.0, 0.0, 0.0).unwrap();
    let lens = RadTan::new([-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]).unwrap();
    let point = Vec3::from_rows([[3.0], [0.0], [1.0]]);
    assert!(lens.project(&camera, &point).is_ok());
}

#[test]
fn point_jacobian_ignores_unused_calibration_columns() {
    let camera = Pinhole::new(100.0_f32, 100.0, 0.0, 0.0).unwrap();
    let model = PinholeRadTan::new(camera, RadTan::new([0.0; 4]).unwrap());
    let point = Vec3::from_rows([[1e8], [0.0], [1.0]]);
    let (pixel, jacobian) = model.project_with_jacobian(&point).unwrap();
    assert_eq!(
        (pixel, jacobian),
        camera.project_with_jacobian(&point).unwrap()
    );
    let expected = [[100.0, 0.0, -1e10], [0.0, 100.0, 0.0]];
    assert_eq!(jacobian.into_rows(), expected);
}

#[test]
fn unproject_finds_the_root_inside_the_radial_limit() {
    let camera = Pinhole::new(100.0_f64, 100.0, 0.0, 0.0).unwrap();
    for (k1, k2, x) in [(0.45, -0.24, 1.1_f64), (0.3, -0.1, 1.4)] {
        let lens = RadTan::new([k1, k2, 0.0, 0.0]).unwrap();
        let point = Vec3::from_rows([[x], [0.0], [1.0]]);
        let pixel = lens.project(&camera, &point).unwrap();
        let [[bx], [by], [bz]] = lens.unproject(&camera, &pixel).unwrap().into_rows();
        let norm = x.hypot(1.0);
        assert_near([bx, by], [x / norm, 0.0], 1e-12);
        assert!((bz - 1.0 / norm).abs() <= 1e-12);
    }
}

#[test]
fn nonnegative_radial_coefficients_have_no_radial_limit() {
    let camera = Pinhole::new(100.0_f32, 100.0, 0.0, 0.0).unwrap();
    let lens = RadTan::new([0.096, 0.0, 0.0, 0.0]).unwrap();
    let point = Vec3::from_rows([[1e4], [0.0], [1.0]]);
    let [u, v] = lens.project(&camera, &point).unwrap();
    assert!((u / 9.6e12 - 1.0).abs() < 1e-5, "{u}");
    assert_eq!(v, 0.0);

    let camera = Pinhole::new(100.0_f64, 100.0, 0.0, 0.0).unwrap();
    let lens = RadTan::new([1e160, 0.0, 0.0, 0.0]).unwrap();
    let axis = Vec3::from_rows([[0.0], [0.0], [1.0]]);
    assert_eq!(lens.project(&camera, &axis), Ok([0.0, 0.0]));
}

#[test]
fn unproject_recovers_a_strongly_distorted_far_off_axis_point() {
    let camera = Pinhole::new(100.0_f64, 100.0, 0.0, 0.0).unwrap();
    let lens = RadTan::new([0.4, 0.36, 0.0, 0.0]).unwrap();
    for x in [2.0_f64, 3.0] {
        let point = Vec3::from_rows([[x], [0.0], [1.0]]);
        let pixel = lens.project(&camera, &point).unwrap();
        let [xd, yd] = [pixel[0] / 100.0, pixel[1] / 100.0];
        assert_near(lens.undistort([xd, yd]).unwrap(), [x, 0.0], 1e-12);
        let [[bx], [by], [bz]] = lens.unproject(&camera, &pixel).unwrap().into_rows();
        let norm = x.hypot(1.0);
        assert_near([bx, by], [x / norm, 0.0], 1e-12);
        assert!((bz - 1.0 / norm).abs() <= 1e-12);
    }
}

#[test]
fn unproject_recovers_a_far_off_axis_point_past_a_radial_inflection() {
    let camera = Pinhole::new(1.0_f64, 1.0, 0.0, 0.0).unwrap();
    let lens = RadTan::new([-0.28, 0.074, 0.00019, 0.000018]).unwrap();
    for y in [6.0_f64, 8.0, 100.0] {
        let point = Vec3::from_rows([[0.0], [y], [1.0]]);
        let pixel = lens.project(&camera, &point).unwrap();
        let [[bx], [by], [bz]] = lens.unproject(&camera, &pixel).unwrap().into_rows();
        let norm = y.hypot(1.0);
        assert_near([bx, by], [0.0, y / norm], 1e-12);
        assert!((bz - 1.0 / norm).abs() <= 1e-12, "{y}");
    }
}

#[test]
fn unproject_recovers_a_point_beside_a_flat_inflection() {
    let camera = Pinhole::new(100.0_f64, 100.0, 0.0, 0.0).unwrap();
    let k = [-0.4777607098158895, 0.10389610254238293, 0.0, 0.0];
    let lens = RadTan::new(k).unwrap();
    let [x, y] = [0.01021609603069109_f64, -1.8956159355533768];
    let point = Vec3::from_rows([[x], [y], [1.0]]);
    let pixel = lens.project(&camera, &point).unwrap();
    let [[bx], [by], [bz]] = lens.unproject(&camera, &pixel).unwrap().into_rows();
    let norm = x.hypot(y).hypot(1.0);
    assert_near([bx, by], [x / norm, y / norm], 1e-12);
    assert!((bz - 1.0 / norm).abs() <= 1e-12);
}

#[test]
fn rejects_points_folded_by_the_tangential_terms() {
    let camera = Pinhole::new(100.0_f64, 100.0, 0.0, 0.0).unwrap();
    let lens = RadTan::new([-0.3, 0.02, 0.01, 0.0]).unwrap();
    let ray = |y| Vec3::from_rows([[0.0], [y], [1.0]]);
    assert!(lens.project(&camera, &ray(-1.0)).is_ok());
    let refused = Err(VioError::InvalidProjection);
    assert_eq!(lens.project(&camera, &ray(-1.1)), refused);
    let jacobian = PinholeRadTan::new(camera, lens).project_with_jacobian(&ray(-1.1));
    assert_eq!(jacobian.map(|r| r.0), refused);
    let full = lens.project_with_intrinsics(&camera, &ray(-1.1));
    assert_eq!(full.map(|r| r.pixel), refused);
}

#[test]
fn undistort_retries_when_tangential_terms_move_the_target_inward() {
    let camera = Pinhole::new(100.0_f64, 100.0, 0.0, 0.0).unwrap();
    let k = [
        -0.42102075258370414,
        0.08013717930828462,
        0.00014409815909504188,
        -0.0005999848338440521,
    ];
    let lens = RadTan::new(k).unwrap();
    let [x, y] = [1.3888486465232615_f64, -0.0685147827718291];
    let pixel = lens
        .project(&camera, &Vec3::from_rows([[x], [y], [1.0]]))
        .unwrap();
    let actual = lens.undistort(pixel.map(|v| v / 100.0)).unwrap();
    assert_near(actual, [x, y], 1e-12);
}

#[test]
fn rejects_points_past_two_folds_of_the_tangential_terms() {
    let camera = Pinhole::new(100.0_f64, 100.0, 0.0, 0.0).unwrap();
    let lens = RadTan::new([-0.42, 0.081, 0.01, 0.0]).unwrap();
    let ray = |y| Vec3::from_rows([[0.0], [y], [1.0]]);
    assert!(lens.project(&camera, &ray(-1.0)).is_ok());
    // The determinant is positive at y = -1.5, but negative near y = -1.25.
    let refused = Err(VioError::InvalidProjection);
    assert_eq!(lens.project(&camera, &ray(-1.5)), refused);
    let jacobian = PinholeRadTan::new(camera, lens).project_with_jacobian(&ray(-1.5));
    assert_eq!(jacobian.map(|r| r.0), refused);
    let full = lens.project_with_intrinsics(&camera, &ray(-1.5));
    assert_eq!(full.map(|r| r.pixel), refused);
    assert_eq!(
        lens.unproject(&camera, &[0.0, -63.009375]).map(|_| ()),
        Ok(())
    );
    let other = lens.undistort([0.0, -0.63009375]).unwrap();
    assert_near(other, [0.0, -0.98992], 1e-5);
}

#[test]
fn unproject_recovers_a_regular_ray_beside_a_folded_root() {
    let camera = Pinhole::new(100.0_f64, 100.0, 0.0, 0.0).unwrap();
    let k = [
        0.2698759563969777,
        -0.10225885950225294,
        0.003302863009963228,
        -0.01565097015006553,
    ];
    let lens = RadTan::new(k).unwrap();
    let [x, y] = [0.848215382325396_f64, 1.27818176545804];
    let pixel = lens
        .project(&camera, &Vec3::from_rows([[x], [y], [1.0]]))
        .unwrap();
    let actual = lens.undistort(pixel.map(|v| v / 100.0)).unwrap();
    assert_near(actual, [x, y], 1e-8);
    let [[rx], [ry], [rz]] = lens.unproject(&camera, &pixel).unwrap().into_rows();
    assert_near([rx / rz, ry / rz], [x, y], 1e-8);
}

#[test]
fn accepts_a_regular_ray_far_off_the_axis() {
    let camera = Pinhole::new(1.0_f64, 1.0, 0.0, 0.0).unwrap();
    let lens = RadTan::new([-0.28, 0.074, 0.00019, 0.000018]).unwrap();
    let ray = |y| Vec3::from_rows([[0.0], [y], [1.0]]);
    assert!(lens.project(&camera, &ray(1_000.0)).is_ok());
    assert!(lens.project(&camera, &ray(10_000.0)).is_ok());
    let folded = RadTan::new([-0.42, 0.081, 0.01, 0.0]).unwrap();
    let refused = Err(VioError::InvalidProjection);
    assert_eq!(folded.project(&camera, &ray(-1.5)), refused);
}

#[test]
fn rejects_folded_points_when_the_segment_polynomial_overflows() {
    let refused = Err(VioError::InvalidProjection);
    let camera = Pinhole::new(1.0_f32, 1.0, 0.0, 0.0).unwrap();
    let folded = RadTan::new([-0.42_f32, 0.081, 0.01, 0.0]).unwrap();
    for y in [-1e4_f32, -1e5] {
        let ray = Vec3::from_rows([[0.0], [y], [1.0]]);
        assert_eq!(folded.project(&camera, &ray), refused, "{y}");
    }
    let regular = RadTan::new([-0.28_f32, 0.074, 0.00019, 0.000018]).unwrap();
    let ray = Vec3::from_rows([[0.0], [1e5], [1.0]]);
    assert!(regular.project(&camera, &ray).is_ok());
    let camera = Pinhole::new(1.0_f64, 1.0, 0.0, 0.0).unwrap();
    let folded = RadTan::new([-0.42, 0.081, 0.01, 0.0]).unwrap();
    let ray = Vec3::from_rows([[0.0], [-1e45], [1.0]]);
    let outcome = folded.project(&camera, &ray);
    assert_eq!(outcome, Err(VioError::InvalidProjection));
}

#[test]
fn rejects_a_fold_inside_radius_one_in_the_split_proof() {
    let camera = Pinhole::new(1.0_f64, 1.0, 0.0, 0.0).unwrap();
    let lens = RadTan::new([-1.68, 1.296, 0.02, 0.0]).unwrap();
    // The determinant is negative near radius 0.625 and positive at the point.
    let ray = Vec3::from_rows([[0.0], [-2.0], [1.0]]);
    let outcome = lens.project(&camera, &ray);
    assert_eq!(outcome, Err(VioError::InvalidProjection));
}

#[test]
fn accepts_a_far_ray_when_the_segment_polynomial_overflows_without_k2() {
    let camera = Pinhole::new(1.0_f32, 1.0, 0.0, 0.0).unwrap();
    let lens = RadTan::new([0.1_f32, 0.0, 0.001, 0.0]).unwrap();
    for y in [2e11_f32, 5e11, 1e12] {
        let ray = Vec3::from_rows([[0.0], [y], [1.0]]);
        assert!(lens.project(&camera, &ray).is_ok(), "{y}");
    }
    let camera = Pinhole::new(1.0_f64, 1.0, 0.0, 0.0).unwrap();
    let lens = RadTan::new([0.1, 0.0, 0.001, 0.0]).unwrap();
    let ray = Vec3::from_rows([[0.0], [1e88], [1.0]]);
    assert!(lens.project(&camera, &ray).is_ok());
}

#[test]
fn unproject_accepts_a_root_where_distorted_terms_cancel() {
    let camera = Pinhole::new(1.0_f64, 1.0, 0.0, 0.0).unwrap();
    let rows = [
        (
            [
                -0.01269900438860911,
                0.00013443225009725508,
                -0.043907991388156355,
                -0.018039937452314005,
            ],
            [-14.957399012869635, 1.686158646663702],
        ),
        ([-0.0191, 0.000183, -0.203, -0.354], [-6.62, 2.26]),
    ];
    for (coefficients, [x, y]) in rows {
        let lens = RadTan::new(coefficients).unwrap();
        let pixel = lens.project(&camera, &Vec3::from_rows([[x], [y], [1.0]]));
        let ray = lens.unproject(&camera, &pixel.unwrap()).expect("root");
        let [[a], [b], [c]] = ray.into_rows();
        let norm = (x * x + y * y + 1.0).sqrt();
        assert_near([a, b], [x / norm, y / norm], 1e-12);
        assert!((c - 1.0 / norm).abs() <= 1e-12);
    }
}

#[test]
fn unproject_recovers_rays_almost_perpendicular_to_the_axis() {
    fn check<T>(one: T, k: [T; 4], y: T, expected: [T; 3], tolerance: T)
    where
        T: vio_math::Scalar + std::fmt::Debug + PartialOrd + std::ops::Sub<Output = T>,
        T: std::ops::Add<Output = T> + std::ops::Mul<Output = T> + std::ops::Div<Output = T>,
    {
        let camera = Pinhole::new(one, one, T::ZERO, T::ZERO).unwrap();
        let lens = RadTan::new(k).unwrap();
        let point = Vec3::from_rows([[T::ZERO], [y], [one]]);
        let pixel = lens.project(&camera, &point).unwrap();
        let ray = lens.unproject(&camera, &pixel).expect("root").into_rows();
        for ([actual], expected) in ray.into_iter().zip(expected) {
            assert!((actual - expected).abs() <= tolerance, "{y:?}: {actual:?}");
        }
    }
    for k in [[-0.28_f32, 0.074, 0.0, 0.0], [0.1, 0.01, 0.0, 0.0]] {
        for y in [2e4_f32, 1e5] {
            check(1.0, k, y, [0.0, 1.0, 1.0 / y], 1e-6);
        }
    }
    for k in [[-0.28_f64, 0.074, 0.0, 0.0], [0.1, 0.01, 0.0, 0.0]] {
        check(1.0, k, 1e12, [0.0, 1.0, 1e-12], 1e-14);
    }
}
