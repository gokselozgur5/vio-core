use vio_math::{Cholesky, Matrix, VioError};

macro_rules! acceptance {
    ($name:ident, $scalar:ty, $tolerance:expr) => {
        mod $name {
            use super::*;

            #[test]
            fn reconstructs_and_solves_two_right_hand_sides() {
                let matrix = Matrix::<$scalar, 3, 3>::from_rows([
                    [4.0, 2.0, -2.0],
                    [2.0, 5.0, 1.0],
                    [-2.0, 1.0, 6.0],
                ]);
                let factor = Cholesky::factor(&matrix, 0.0).unwrap();
                let lower = factor.lower();
                let reconstructed = lower.checked_mul(&lower.transpose()).unwrap();
                for (actual, expected) in reconstructed
                    .into_rows()
                    .into_iter()
                    .flatten()
                    .zip(matrix.into_rows().into_iter().flatten())
                {
                    assert!((actual - expected).abs() < $tolerance);
                }

                for (rhs, expected) in [
                    ([[2.0], [15.0], [18.0]], [1.0, 2.0, 3.0]),
                    ([[-8.0], [0.0], [14.0]], [-1.0, 0.0, 2.0]),
                ] {
                    let solution = factor.solve(&Matrix::from_rows(rhs)).unwrap();
                    for ([actual], want) in solution.into_rows().into_iter().zip(expected) {
                        assert!((actual - want).abs() < $tolerance);
                    }
                }
            }

            #[test]
            fn positive_damping_resolves_a_zero_pivot() {
                let matrix = Matrix::<$scalar, 2, 2>::from_rows([[1.0, 1.0], [1.0, 1.0]]);
                assert_eq!(
                    Cholesky::factor(&matrix, 0.0),
                    Err(VioError::SingularMatrix)
                );
                let factor = Cholesky::factor(&matrix, 1.0).unwrap();
                let solution = factor.solve(&Matrix::from_rows([[3.0], [0.0]])).unwrap();
                let [[x], [y]] = solution.into_rows();
                assert!((x - 2.0).abs() < $tolerance);
                assert!((y + 1.0).abs() < $tolerance);
            }
        }
    };
}
acceptance!(single, f32, 1e-5);
acceptance!(double, f64, 1e-12);

#[test]
fn factor_rejects_invalid_inputs_and_arithmetic() {
    use VioError::{InvalidParameter, NonFiniteInput, SingularMatrix};

    let max = f64::MAX;
    for (rows, damping, error) in [
        ([[2.0, 1.0], [0.0, 2.0]], 0.0, InvalidParameter),
        ([[1.0, 0.0], [0.0, 1.0]], -1.0, InvalidParameter),
        ([[1.0, 0.0], [0.0, 1.0]], f64::INFINITY, NonFiniteInput),
        ([[1.0, f64::NAN], [0.0, 1.0]], 0.0, NonFiniteInput),
        ([[max, 0.0], [0.0, 1.0]], max, NonFiniteInput),
        ([[1.0, max], [max, 1.0]], 0.0, NonFiniteInput),
        ([[1.0, 2.0], [2.0, 1.0]], 0.0, SingularMatrix),
    ] {
        assert_eq!(
            Cholesky::factor(&Matrix::from_rows(rows), damping),
            Err(error)
        );
    }
}

#[test]
fn solve_rejects_nonfinite_rhs_and_overflow_in_both_passes() {
    let factor = Cholesky::factor(&Matrix::from_rows([[0.25_f64]]), 0.0).unwrap();
    for rhs in [f64::NAN, f64::MAX, f64::MAX / 3.0] {
        assert_eq!(
            factor.solve(&Matrix::from_rows([[rhs]])),
            Err(VioError::NonFiniteInput)
        );
    }
}

#[test]
fn empty_system_has_an_empty_solution() {
    let matrix = Matrix::<f64, 0, 0>::from_rows([]);
    let factor = Cholesky::factor(&matrix, 0.0).unwrap();
    assert_eq!(factor.lower(), &matrix);
    let rhs = Matrix::from_rows([]);
    assert_eq!(factor.solve(&rhs), Ok(rhs));
}

#[test]
fn rejects_roundoff_pivot_and_solves_with_damping() {
    let matrix = Matrix::from_rows([[7.0_f64; 2]; 2]);
    assert_eq!(
        Cholesky::factor(&matrix, 0.0),
        Err(VioError::SingularMatrix)
    );

    let factor = Cholesky::factor(&matrix, 1.0).unwrap();
    let rhs = Matrix::from_rows([[9.0], [6.0]]);
    let [[x], [y]] = factor.solve(&rhs).unwrap().into_rows();
    assert!((x - 2.0).abs() < 1e-12);
    assert!((y + 1.0).abs() < 1e-12);
}

#[test]
fn accepts_tiny_well_conditioned_diagonal_matrix() {
    let scale = 1e-200_f64;
    let matrix = Matrix::from_rows([[scale, 0.0], [0.0, 2.0 * scale]]);
    let factor = Cholesky::factor(&matrix, 0.0).unwrap();
    let rhs = Matrix::from_rows([[scale], [-2.0 * scale]]);
    let [[x], [y]] = factor.solve(&rhs).unwrap().into_rows();
    assert!((x - 1.0).abs() < 1e-12);
    assert!((y + 1.0).abs() < 1e-12);
}
