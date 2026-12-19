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
