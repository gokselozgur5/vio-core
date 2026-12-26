use vio_math::{solve_least_squares_ranked, Matrix, VioError};

#[test]
fn solves_a_full_rank_system_in_input_order() {
    let matrix = Matrix::from_rows([[10.0_f64, 0.0], [0.0, 1.0], [0.0, 0.0]]);
    let rhs = Matrix::from_rows([[20.0], [3.0], [0.0]]);
    let result = solve_least_squares_ranked(&matrix, &rhs, 1e-12).unwrap();
    assert_eq!(result.column_order, [0, 1]);
    assert_eq!(result.rank, 2);
    assert_eq!(result.solution.into_rows(), [[2.0], [3.0]]);
}

#[test]
fn unpivots_a_solution_whose_largest_column_is_last() {
    let matrix = Matrix::from_rows([[1.0_f64, 0.0], [0.0, 10.0], [0.0, 0.0]]);
    let rhs = Matrix::from_rows([[2.0], [30.0], [0.0]]);
    let result = solve_least_squares_ranked(&matrix, &rhs, 1e-12).unwrap();
    assert_eq!(result.column_order, [1, 0]);
    assert_eq!(result.rank, 2);
    assert_eq!(result.solution.into_rows(), [[2.0], [3.0]]);
}

#[test]
fn keeps_the_rank_when_scaled_by_a_power_of_two() {
    let scale = 2.0_f64.powi(-40);
    let matrix = Matrix::from_rows([[scale, 0.0], [0.0, 10.0 * scale], [0.0, 0.0]]);
    let rhs = Matrix::from_rows([[2.0 * scale], [30.0 * scale], [0.0]]);
    let result = solve_least_squares_ranked(&matrix, &rhs, 1e-12).unwrap();
    assert_eq!(result.rank, 2);
    assert_eq!(result.column_order, [1, 0]);
    assert_eq!(result.solution.into_rows(), [[2.0], [3.0]]);
}

#[test]
fn reports_rank_one_for_dependent_columns() {
    let matrix = Matrix::from_rows([[1.0_f64, 2.0], [1.0, 2.0], [1.0, 2.0]]);
    let rhs = Matrix::from_rows([[2.0], [2.0], [2.0]]);
    let result = solve_least_squares_ranked(&matrix, &rhs, 1e-12).unwrap();
    assert_eq!(result.rank, 1);
    assert_eq!(result.column_order, [1, 0]);
    let [[x], [y]] = result.solution.into_rows();
    assert_eq!(x, 0.0);
    assert!((y - 1.0).abs() < 1e-12);
}

#[test]
fn reports_rank_zero_and_rejects_an_unusable_tolerance() {
    let matrix = Matrix::from_rows([[0.0_f64], [0.0]]);
    let rhs = Matrix::from_rows([[1.0], [1.0]]);
    let result = solve_least_squares_ranked(&matrix, &rhs, 0.0).unwrap();
    assert_eq!(result.rank, 0);
    assert_eq!(result.solution.into_rows(), [[0.0]]);
    for tolerance in [-1.0, 1.0, f64::NAN] {
        let error = solve_least_squares_ranked(&matrix, &rhs, tolerance).unwrap_err();
        assert_eq!(error, VioError::InvalidParameter);
    }
}
