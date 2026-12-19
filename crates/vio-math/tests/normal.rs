use vio_math::Matrix;

macro_rules! acceptance_cases {
    ($scalar:ty, $rectangular:ident, $singular:ident) => {
        #[test]
        fn $rectangular() {
            let jacobian = Matrix::<$scalar, 3, 2>::from_rows([[1., 0.], [0., 2.], [1., 1.]]);
            let residual = Matrix::from_rows([[1.], [-1.], [2.]]);
            let normal = jacobian.normal_equations(&residual).unwrap();

            assert_eq!(normal.hessian.into_rows(), [[2., 1.], [1., 5.]]);
            assert_eq!(normal.gradient.into_rows(), [[3.], [0.]]);
        }

        #[test]
        fn $singular() {
            let jacobian = Matrix::<$scalar, 2, 2>::from_rows([[1., 1.], [1., 1.]]);
            let residual = Matrix::from_rows([[1.], [2.]]);
            let normal = jacobian.normal_equations(&residual).unwrap();

            assert_eq!(normal.hessian.into_rows(), [[2., 2.], [2., 2.]]);
            assert_eq!(normal.hessian, normal.hessian.transpose());
            assert_eq!(normal.gradient.into_rows(), [[3.], [3.]]);
        }
    };
}

acceptance_cases!(f32, rectangular_f32, singular_f32);
acceptance_cases!(f64, rectangular_f64, singular_f64);
