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
