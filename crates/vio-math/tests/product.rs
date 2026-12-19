use vio_math::{Matrix, VioError};

macro_rules! exact_products {
    ($test:ident, $scalar:ty) => {
        #[test]
        fn $test() {
            let lhs: Matrix<$scalar, 2, 3> = Matrix::from_rows([[1., 2., 3.], [4., 5., 6.]]);
            let rhs = Matrix::from_rows([[7., 8.], [9., 10.], [11., 12.]]);
            let expected = Matrix::from_rows([[58., 64.], [139., 154.]]);
            assert_eq!(lhs.checked_mul(&rhs), Ok(expected));
            assert_eq!(
                Matrix::<$scalar, 2, 2>::identity().checked_mul(&lhs),
                Ok(lhs)
            );
            assert_eq!(
                lhs.checked_mul(&Matrix::<$scalar, 3, 3>::identity()),
                Ok(lhs)
            );
            assert_eq!(
                lhs.checked_mul(&Matrix::<$scalar, 3, 2>::zeros()),
                Ok(Matrix::zeros())
            );
        }
    };
}

exact_products!(exact_f32_products, f32);
exact_products!(exact_f64_products, f64);

macro_rules! invalid_products {
    ($test:ident, $scalar:ty) => {
        #[test]
        fn $test() {
            let identity = Matrix::<$scalar, 1, 1>::identity();
            let nan = Matrix::from_rows([[<$scalar>::NAN]]);
            let infinite = Matrix::from_rows([[<$scalar>::INFINITY]]);
            let max = Matrix::from_rows([[<$scalar>::MAX]]);
            let two = Matrix::from_rows([[2.]]);
            let error = Err(VioError::NonFiniteInput);
            assert_eq!(identity.checked_mul(&nan), error);
            assert_eq!(infinite.checked_mul(&identity), error);
            assert_eq!(max.checked_mul(&two), error);

            let lhs = Matrix::from_rows([[<$scalar>::MAX, <$scalar>::MAX]]);
            let rhs = Matrix::from_rows([[1.], [1.]]);
            assert_eq!(lhs.checked_mul(&rhs), error);
        }
    };
}

invalid_products!(invalid_f32_products, f32);
invalid_products!(invalid_f64_products, f64);

#[test]
fn validates_operands_for_empty_outputs() {
    let empty_columns = Matrix::<f32, 1, 0>::zeros();
    let nan = Matrix::from_rows([[f32::NAN]]);
    assert_eq!(
        nan.checked_mul(&empty_columns),
        Err(VioError::NonFiniteInput)
    );

    let empty_rows = Matrix::<f64, 0, 1>::zeros();
    let infinite = Matrix::from_rows([[f64::NEG_INFINITY]]);
    assert_eq!(
        empty_rows.checked_mul(&infinite),
        Err(VioError::NonFiniteInput)
    );
}

#[test]
fn zero_inner_dimension_produces_zeros() {
    let lhs = Matrix::<f64, 2, 0>::zeros();
    let rhs = Matrix::<f64, 0, 3>::zeros();
    assert_eq!(lhs.checked_mul(&rhs), Ok(Matrix::zeros()));
}
