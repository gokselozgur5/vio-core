use vio_math::Matrix;

#[test]
fn transpose_swaps_rectangular_dimensions() {
    let rows = [[1, 2, 3], [4, 5, 6]];
    let matrix = Matrix::from_rows(rows);
    let transposed: Matrix<i32, 3, 2> = matrix.transpose();
    assert_eq!(transposed.into_rows(), [[1, 4], [2, 5], [3, 6]]);
    assert_eq!(transposed.transpose().into_rows(), rows);
}

#[test]
fn transpose_supports_empty_dimensions() {
    let empty: Matrix<f32, 0, 3> = Matrix::from_rows([]);
    let transposed: Matrix<f32, 3, 0> = empty.transpose();
    assert_eq!(transposed.into_rows(), [[], [], []]);
    assert_eq!(transposed.transpose(), empty);
}
