use vio_math::{solve_least_squares_ranked, Matrix};

#[test]
fn solves_a_full_rank_system_in_input_order() {
    let matrix = Matrix::from_rows([[10.0_f64, 0.0], [0.0, 1.0], [0.0, 0.0]]);
    let rhs = Matrix::from_rows([[20.0], [3.0], [0.0]]);
    let result = solve_least_squares_ranked(&matrix, &rhs).unwrap();
    assert_eq!(result.column_order, [0, 1]);
    assert_eq!(result.rank, 2);
    assert_eq!(result.solution.into_rows(), [[2.0], [3.0]]);
}
