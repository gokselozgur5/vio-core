use vio_math::{Cholesky, Matrix, VioError};

fn factor() -> Cholesky<f64, 3> {
    let rows = [[4.0, 2.0, 0.0], [2.0, 5.0, 2.0], [0.0, 2.0, 5.0]];
    Cholesky::factor(&Matrix::from_rows(rows), 0.0).unwrap()
}

#[test]
fn selects_inverse_columns_in_requested_order() {
    let mut out = Matrix::from_rows([[0.0; 2]; 3]);
    factor().inverse_columns([2, 0], &mut out).unwrap();
    let expected: [[f64; 2]; 3] = [[0.0625, 0.328125], [-0.125, -0.15625], [0.25, 0.0625]];
    for (row, want) in out.into_rows().iter().zip(expected) {
        for (actual, want) in row.iter().zip(want) {
            assert!((actual - want).abs() < 1e-12);
        }
    }
}

#[test]
fn out_of_range_column_leaves_output_untouched() {
    let before = Matrix::from_rows([[7.0; 2]; 3]);
    let mut out = before;
    let result = factor().inverse_columns([0, 3], &mut out);
    assert_eq!(result, Err(VioError::InvalidParameter));
    assert_eq!(out, before);
}

#[test]
fn later_column_overflow_leaves_output_untouched() {
    let matrix = Matrix::from_rows([[1.0, 0.0], [0.0, 1e-320]]);
    let factor = Cholesky::<f64, 2>::factor(&matrix, 0.0).unwrap();
    let before = Matrix::from_rows([[7.0; 2]; 2]);
    let mut out = before;
    let result = factor.inverse_columns([0, 1], &mut out);
    assert_eq!(result, Err(VioError::NonFiniteInput));
    assert_eq!(out, before);
}

#[test]
fn selects_inverse_columns_in_requested_order_in_f32() {
    let rows = [[4.0, 2.0, 0.0], [2.0, 5.0, 2.0], [0.0, 2.0, 5.0]];
    let factor = Cholesky::<f32, 3>::factor(&Matrix::from_rows(rows), 0.0).unwrap();
    let mut out = Matrix::from_rows([[0.0; 2]; 3]);
    factor.inverse_columns([2, 0], &mut out).unwrap();
    let expected: [[f32; 2]; 3] = [[0.0625, 0.328125], [-0.125, -0.15625], [0.25, 0.0625]];
    for (row, want) in out.into_rows().iter().zip(expected) {
        for (actual, want) in row.iter().zip(want) {
            assert!((actual - want).abs() < 1e-6);
        }
    }
    let before = Matrix::from_rows([[7.0; 2]; 3]);
    let mut out = before;
    let result = factor.inverse_columns([0, 3], &mut out);
    assert_eq!(result, Err(VioError::InvalidParameter));
    assert_eq!(out, before);
}

#[test]
fn later_column_overflow_leaves_output_untouched_in_f32() {
    let matrix = Matrix::from_rows([[1.0, 0.0], [0.0, 1e-40_f32]]);
    let factor = Cholesky::<f32, 2>::factor(&matrix, 0.0).unwrap();
    let before = Matrix::from_rows([[7.0; 2]; 2]);
    let mut out = before;
    let result = factor.inverse_columns([0, 1], &mut out);
    assert_eq!(result, Err(VioError::NonFiniteInput));
    assert_eq!(out, before);
}
