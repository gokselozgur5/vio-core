use vio_math::{solve_least_squares, Matrix, VioError};

#[test]
fn recovers_planted_increment_with_orthogonal_noise() {
    let jacobian = Matrix::from_rows([[1.0_f64, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]]);
    let rhs = Matrix::from_rows([[0.0], [-3.0], [0.0], [6.0]]);
    let increment = solve_least_squares(&jacobian, &rhs).unwrap();
    let [[x], [y]] = increment.into_rows();
    assert!((x - 2.0).abs() < 1e-12);
    assert!((y + 3.0).abs() < 1e-12);

    let predicted = jacobian.checked_mul(&increment).unwrap().into_rows();
    let observed = rhs.into_rows();
    let residual = Matrix::from_rows(core::array::from_fn(|i| [predicted[i][0] - observed[i][0]]));
    for ([actual], expected) in residual.into_rows().into_iter().zip([2.0, 0.0, -1.0, -1.0]) {
        assert!((actual - expected).abs() < 1e-12);
    }
    for [projection] in jacobian
        .transpose()
        .checked_mul(&residual)
        .unwrap()
        .into_rows()
    {
        assert!(projection.abs() < 1e-12);
    }
}

#[test]
fn rejects_dependent_nonzero_columns() {
    let matrix = Matrix::from_rows([[1.0_f64, 2.0], [-2.0, -4.0], [3.0, 6.0]]);
    let rhs = Matrix::from_rows([[1.0], [2.0], [3.0]]);
    assert_eq!(
        solve_least_squares(&matrix, &rhs),
        Err(VioError::SingularMatrix)
    );
}
