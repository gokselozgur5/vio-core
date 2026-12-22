use vio_math::{Matrix, Vec3, VioError};

#[test]
fn extreme_f64_norms_match_rescaled_host_reference() {
    let components = [1.0_f64, -2.0, 2.0];
    let unit_norm = components
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();

    for scale in [1e200, 1e-200] {
        let vector = Vec3::from_rows(components.map(|value| [value * scale]));
        let expected = unit_norm * scale;
        let actual = vector.checked_norm().unwrap();
        assert!((actual / expected - 1.0).abs() <= 4.0 * f64::EPSILON);
    }
}

#[test]
fn checked_norm_validates_inputs_and_result() {
    let zero = Vec3::<f64>::from_rows([[0.0], [-0.0], [0.0]]);
    assert_eq!(zero.checked_norm().unwrap().to_bits(), 0);

    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let vector = Vec3::from_rows([[1e200], [invalid], [0.0]]);
        assert_eq!(vector.checked_norm(), Err(VioError::NonFiniteInput));
    }

    let max = Matrix::from_rows([[f64::MAX], [0.0]]);
    assert_eq!(max.checked_norm(), Ok(f64::MAX));

    let overflowing = Matrix::from_rows([[f64::MAX], [f64::MAX]]);
    assert_eq!(overflowing.checked_norm(), Err(VioError::NonFiniteInput));
}

#[test]
fn extreme_f32_norms_stay_representable() {
    for scale in [1e30_f32, 1e-30] {
        let vector = Matrix::from_rows([[3.0 * scale], [-4.0 * scale]]);
        let expected = 5.0 * scale;
        let actual = vector.checked_norm().unwrap();
        assert!((actual / expected - 1.0).abs() <= 4.0 * f32::EPSILON);
    }
}
