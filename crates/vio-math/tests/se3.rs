use vio_math::{Matrix, Se3, Vec3, VioError};

fn close<const N: usize>(actual: Matrix<f64, N, 1>, expected: [f64; N]) {
    for ([actual], expected) in actual.into_rows().into_iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }
}

fn screw() -> Se3<f64> {
    // A quarter turn about the line through (1, 2, 0), with axial travel of 3.
    let angle = core::f64::consts::FRAC_PI_2;
    Se3::exp(&Matrix::from_rows(
        [2.0 * angle, -angle, 3.0, 0.0, 0.0, angle].map(|x| [x]),
    ))
    .unwrap()
}

#[test]
fn exponential_matches_independent_screw_transform() {
    let point = Vec3::from_rows([[4.0], [-1.0], [2.0]]);
    // Subtract the axis origin, rotate (x, y) to (-y, x), and restore the origin.
    close(screw().act(&point).unwrap(), [4.0, 5.0, 5.0]);
    close(screw().trans, [3.0, 1.0, 3.0]);
}

#[test]
fn composition_and_inverse_act_on_off_axis_points() {
    let pose = screw();
    let shift = Se3 {
        trans: Vec3::from_rows([[2.0], [-1.0], [4.0]]),
        ..Se3::identity()
    };
    let point = Vec3::from_rows([[4.0], [-1.0], [2.0]]);
    let composed = pose.compose(&shift).unwrap();
    close(composed.act(&point).unwrap(), [5.0, 7.0, 9.0]);
    close(
        shift.compose(&pose).unwrap().act(&point).unwrap(),
        [6.0, 4.0, 9.0],
    );
    let transformed = Vec3::from_rows([[5.0], [7.0], [9.0]]);
    close(
        composed.inverse().unwrap().act(&transformed).unwrap(),
        [4.0, -1.0, 2.0],
    );
}

#[test]
fn pure_translation_matches_point_offset() {
    let coordinates = [1.0, -2.0, 3.0, 0.0, 0.0, 0.0];
    let pose = Se3::exp(&Matrix::from_rows(coordinates.map(|x| [x]))).unwrap();
    close(
        pose.act(&Vec3::from_rows([[4.0], [5.0], [6.0]])).unwrap(),
        [5.0, 3.0, 9.0],
    );
    close(pose.log().unwrap(), coordinates);
}

#[test]
fn small_rotation_preserves_translation_coupling() {
    for angle in [1e-10, 1e-8, 1e-6] {
        let coordinates = [1.0, 2.0, 3.0, 0.0, 0.0, angle];
        let pose = Se3::exp(&Matrix::from_rows(coordinates.map(|x| [x]))).unwrap();
        close(pose.trans, [1.0 - angle, 2.0 + angle / 2.0, 3.0]);
        close(pose.log().unwrap(), coordinates);
    }
}

#[test]
fn near_pi_log_recovers_off_axis_tangent() {
    let angle = core::f64::consts::PI - 1e-5;
    let coordinates = [1.0, -2.0, 3.0, -0.6 * angle, 0.0, -0.8 * angle];
    let pose = Se3::exp(&Matrix::from_rows(coordinates.map(|x| [x]))).unwrap();
    close(pose.log().unwrap(), coordinates);
}

#[test]
fn single_precision_tangent_round_trip() {
    let angle = core::f32::consts::PI - 1e-5;
    let coordinates = [1.0, -2.0, 3.0, 0.0, 0.0, angle];
    let pose = Se3::exp(&Matrix::from_rows(coordinates.map(|x| [x]))).unwrap();
    let actual = pose.log().unwrap().into_rows();
    for ([actual], expected) in actual.into_iter().zip(coordinates) {
        assert!((actual - expected).abs() < 2e-6, "{actual} != {expected}");
    }
}

#[test]
fn rejects_non_finite_inputs_and_overflow() {
    for tangent in [
        [f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, f64::INFINITY, 0.0],
        [0.0, 0.0, 0.0, f64::MAX, f64::MAX, 0.0],
    ] {
        assert_eq!(
            Se3::exp(&Matrix::from_rows(tangent.map(|x| [x]))),
            Err(VioError::NonFiniteInput)
        );
    }

    let point = Vec3::from_rows([[f64::INFINITY], [0.0], [0.0]]);
    let invalid = Se3 {
        trans: point,
        ..Se3::identity()
    };
    assert_eq!(Se3::identity().act(&point), Err(VioError::NonFiniteInput));
    assert_eq!(invalid.log(), Err(VioError::NonFiniteInput));
    assert_eq!(invalid.inverse(), Err(VioError::NonFiniteInput));

    let large = Se3 {
        trans: Vec3::from_rows([[f64::MAX], [0.0], [0.0]]),
        ..Se3::identity()
    };
    assert_eq!(large.compose(&large), Err(VioError::NonFiniteInput));
}
