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

#[test]
fn empty_rows_produce_zero_contribution() {
    let jacobian = Matrix::<f64, 0, 2>::zeros();
    let normal = jacobian.normal_equations(&Matrix::zeros()).unwrap();
    assert_eq!(normal.hessian.into_rows(), [[0., 0.], [0., 0.]]);
    assert_eq!(normal.gradient.into_rows(), [[0.], [0.]]);
}

#[test]
fn empty_columns_still_require_a_finite_residual() {
    let jacobian = Matrix::<f32, 1, 0>::zeros();
    let normal = jacobian.normal_equations(&Matrix::zeros()).unwrap();
    assert_eq!(normal.hessian, Matrix::zeros());
    assert_eq!(normal.gradient, Matrix::zeros());

    let residual = Matrix::from_rows([[f32::NAN]]);
    assert_eq!(
        jacobian.normal_equations(&residual),
        Err(vio_math::VioError::NonFiniteInput)
    );
}

#[test]
fn rejects_non_finite_jacobian_and_overflow_in_either_product() {
    let error = Err(vio_math::VioError::NonFiniteInput);
    let infinite = Matrix::<f64, 1, 1>::from_rows([[f64::INFINITY]]);
    assert_eq!(infinite.normal_equations(&Matrix::zeros()), error);

    let max = Matrix::<f64, 1, 1>::from_rows([[f64::MAX]]);
    assert_eq!(max.normal_equations(&Matrix::zeros()), error);

    let two = Matrix::<f64, 1, 1>::from_rows([[2.]]);
    assert_eq!(two.normal_equations(&max), error);
}
