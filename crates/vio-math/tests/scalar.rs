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
