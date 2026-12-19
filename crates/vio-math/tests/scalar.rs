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
                0.785_398_2,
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
