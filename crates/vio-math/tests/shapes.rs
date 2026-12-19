use vio_math::{Matrix, Vec3};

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

#[test]
fn vec3_has_three_rows_and_one_column() {
    let column: Vec3<f32> = Matrix::from_rows([[1.0], [2.0], [3.0]]);
    assert_eq!(column.into_rows(), [[1.0], [2.0], [3.0]]);
    assert_eq!(column.transpose().into_rows(), [[1.0, 2.0, 3.0]]);
}

#[test]
fn zero_and_identity_support_both_float_types() {
    let zeros32 = Matrix::<f32, 2, 3>::zeros();
    let zeros64 = Matrix::<f64, 3, 2>::zeros();
    assert_eq!(zeros32.into_rows(), [[0.0; 3]; 2]);
    assert_eq!(zeros64.into_rows(), [[0.0; 2]; 3]);
    assert_eq!(Matrix::<f32, 1, 1>::identity().into_rows(), [[1.0]]);
    assert_eq!(
        Matrix::<f64, 3, 3>::identity().into_rows(),
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    );
}
