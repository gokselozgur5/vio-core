use vio_math::{EstimatorScalar, Matrix, Scalar};

#[test]
fn matrix_fixture_in_both_precisions() {
    macro_rules! fixture {
        ($scalar:ty) => {{
            let lhs = Matrix::<$scalar, 2, 2>::from_rows([[1.0, 2.0], [3.0, 4.0]]);
            let rhs = Matrix::from_rows([[2.0], [-1.0]]);
            let result = lhs.checked_mul(&rhs).unwrap().into_rows();
            assert_eq!(result, [[<$scalar as Scalar>::ZERO], [2.0]]);
            result
        }};
    }
    let _: [[f64; 1]; 2] = fixture!(EstimatorScalar);
    fixture!(f32);
}

#[test]
fn elementary_functions_agree_with_host_references() {
    macro_rules! compare {
        ($scalar:ty, $large:expr) => {{
            let tolerance = 4.0 * <$scalar>::EPSILON;
            for input in [
                <$scalar>::from_bits(1),
                0.25,
                0.79,
                1.0,
                3.0,
                $large,
                <$scalar>::MAX,
            ] {
                let (sin, cos) = <$scalar as Scalar>::sin_cos(input);
                let (expected_sin, expected_cos) = input.sin_cos();
                assert!((sin - expected_sin).abs() <= tolerance, "{input}");
                assert!((cos - expected_cos).abs() <= tolerance, "{input}");

                let root = <$scalar as Scalar>::sqrt(input);
                assert!((root / input.sqrt() - 1.0).abs() <= tolerance, "{input}");

                for (y, x) in [(input, 1.0), (-input, 1.0), (1.0, -input), (input, -1.0)] {
                    let angle = <$scalar as Scalar>::atan2(y, x);
                    assert!((angle - y.atan2(x)).abs() <= tolerance, "{y}, {x}");
                }
            }
        }};
    }
    compare!(f32, 1e30);
    compare!(f64, 1e300);
}

#[test]
fn scalar_operations_preserve_signed_zero() {
    macro_rules! check {
        ($scalar:ty, $pi:path) => {{
            let zero: $scalar = -0.0;
            let tiny = <$scalar>::from_bits(1);
            assert_eq!(<$scalar as Scalar>::sqrt(zero).to_bits(), zero.to_bits());
            assert_eq!(
                <$scalar as Scalar>::sin_cos(zero).0.to_bits(),
                zero.to_bits()
            );
            assert_eq!(<$scalar as Scalar>::sin_cos(tiny), (tiny, 1.0));
            assert_eq!(
                <$scalar as Scalar>::atan2(zero, 1.0).to_bits(),
                zero.to_bits()
            );
            assert_eq!(<$scalar as Scalar>::atan2(zero, -0.0), -$pi);
        }};
    }
    check!(f32, core::f32::consts::PI);
    check!(f64, core::f64::consts::PI);
}

#[test]
fn checked_operations_report_invalid_input() {
    use vio_math::{checked_atan2, checked_sin_cos, checked_sqrt, VioError};

    assert_eq!(checked_sqrt(-1.0_f32), Err(VioError::InvalidParameter));
    assert_eq!(checked_sqrt(f64::NAN), Err(VioError::NonFiniteInput));
    assert_eq!(
        checked_sin_cos(f32::INFINITY),
        Err(VioError::NonFiniteInput)
    );
    assert_eq!(
        checked_atan2(1.0, f64::NEG_INFINITY),
        Err(VioError::NonFiniteInput)
    );
    assert_eq!(
        checked_atan2(-0.0_f32, 0.0),
        Err(VioError::InvalidParameter)
    );
    assert_eq!(checked_sin_cos(0.0_f32), Ok((0.0, 1.0)));
    assert_eq!(
        checked_atan2(1.0_f64, 0.0),
        Ok(core::f64::consts::FRAC_PI_2)
    );
}
