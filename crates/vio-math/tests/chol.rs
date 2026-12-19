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
