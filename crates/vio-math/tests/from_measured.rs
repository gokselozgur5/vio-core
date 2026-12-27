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

fn diagonal(a: f64, b: f64, c: f64) -> Matrix<f64, 3, 3> {
    Matrix::from_rows([[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]])
}

#[test]
fn accepts_rounded_rotations() {
    assert_accepted(rounded(|x| (x * 1e9).round() / 1e9));
    assert_accepted(rounded(|x| f64::from(x as f32)));
}

#[test]
fn refuses_what_is_not_a_rotation() {
    let refused = Err(VioError::InvalidParameter);
    let skewed = diagonal(1.001, 1.0, 1.0);
    assert_eq!(So3::from_measured(skewed, TOLERANCE), refused);
    let reflection = diagonal(1.0, 1.0, -1.0);
    assert_eq!(So3::from_measured(reflection, TOLERANCE), refused);
    let unit_rows = Matrix::from_rows([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]]);
    assert_eq!(So3::from_measured(unit_rows, TOLERANCE), refused);
}

#[test]
fn reports_a_singular_matrix_inside_the_tolerance() {
    assert_eq!(
        So3::from_measured(diagonal(1.0, 1.0, 0.0), 1.0),
        Err(VioError::SingularMatrix)
    );
}

#[test]
fn refuses_bad_entries_and_tolerances() {
    let nan = diagonal(f64::NAN, 1.0, 1.0);
    assert_eq!(
        So3::from_measured(nan, TOLERANCE),
        Err(VioError::NonFiniteInput)
    );
    for tolerance in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            So3::from_measured(diagonal(1.0, 1.0, 1.0), tolerance),
            Err(VioError::InvalidParameter)
        );
    }
}

#[test]
fn reports_overflow_and_near_singularity_inside_the_tolerance() {
    assert_eq!(
        So3::from_measured(diagonal(1e120, 1e120, 1e120), 1e300),
        Err(VioError::NonFiniteInput)
    );
    assert_eq!(
        So3::from_measured(diagonal(1.0, 1.0, 1e-10), 1.0),
        Err(VioError::SingularMatrix)
    );
}
