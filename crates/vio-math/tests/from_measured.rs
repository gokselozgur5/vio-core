#![forbid(unsafe_code)]

use vio_math::{Matrix, So3, Vec3, VioError};

const TOLERANCE: f64 = 1e-6;

fn rounded(round: impl Fn(f64) -> f64) -> Matrix<f64, 3, 3> {
    let axis = Vec3::from_rows([[0.3], [-1.1], [0.7]]);
    let exact = So3::exp(&axis).unwrap().matrix().into_rows();
    Matrix::from_rows(exact.map(|row| row.map(&round)))
}

fn assert_accepted(raw: Matrix<f64, 3, 3>) {
    assert_eq!(So3::from_matrix(raw), Err(VioError::InvalidParameter));
    let rotation = So3::from_measured(raw, TOLERANCE).unwrap();
    assert!(So3::from_matrix(rotation.matrix()).is_ok());
}

#[test]
fn accepts_rounded_rotations() {
    assert_accepted(rounded(|x| (x * 1e9).round() / 1e9));
    assert_accepted(rounded(|x| f64::from(x as f32)));
}
