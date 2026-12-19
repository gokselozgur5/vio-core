use vio_math::Matrix;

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
