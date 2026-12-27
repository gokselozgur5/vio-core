#![forbid(unsafe_code)]

use vio_math::{Matrix, VioError};

macro_rules! access_tests {
    ($module:ident, $scalar:ty) => {
        mod $module {
            use super::*;

            #[test]
            fn index_is_row_then_column() {
                let mut m = Matrix::<$scalar, 2, 3>::from_rows([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
                assert_eq!(m[(1, 0)], 4.0);
                m[(0, 2)] = 9.0;
                assert_eq!(m.into_rows(), [[1.0, 2.0, 9.0], [4.0, 5.0, 6.0]]);
            }

            #[test]
            #[should_panic]
            fn index_out_of_range_panics() {
                let m = Matrix::<$scalar, 2, 3>::zeros();
                let _ = m[(0, 3)];
            }

            #[test]
            fn add_and_sub_are_elementwise() {
                let lhs = Matrix::<$scalar, 1, 2>::from_rows([[1.0, 2.0]]);
                let rhs = Matrix::from_rows([[3.0, 4.0]]);
                assert_eq!(lhs.checked_add(&rhs).unwrap().into_rows(), [[4.0, 6.0]]);
                assert_eq!(lhs.checked_sub(&rhs).unwrap().into_rows(), [[-2.0, -2.0]]);
            }

            #[test]
            fn add_and_sub_reject_non_finite() {
                let one = |value| Matrix::<$scalar, 1, 1>::from_rows([[value]]);
                let max = one(<$scalar>::MAX);
                let error = Err(VioError::NonFiniteInput);
                assert_eq!(max.checked_add(&max), error);
                assert_eq!(one(<$scalar>::MIN).checked_sub(&max), error);
                for bad in [<$scalar>::NAN, <$scalar>::INFINITY] {
                    assert_eq!(one(bad).checked_add(&one(1.0)), error);
                    assert_eq!(one(1.0).checked_sub(&one(bad)), error);
                }
            }

            #[test]
            fn scale_is_elementwise_and_checked() {
                let m = Matrix::<$scalar, 1, 2>::from_rows([[1.0, -2.0]]);
                assert_eq!(m.checked_scale(3.0).unwrap().into_rows(), [[3.0, -6.0]]);
                let one = |value| Matrix::<$scalar, 1, 1>::from_rows([[value]]);
                let error = Err(VioError::NonFiniteInput);
                assert_eq!(one(<$scalar>::MAX).checked_scale(2.0), error);
                assert_eq!(one(<$scalar>::NAN).checked_scale(0.0), error);
                assert_eq!(one(0.0).checked_scale(<$scalar>::INFINITY), error);
            }
        }
    };
}

access_tests!(access_f32, f32);
access_tests!(access_f64, f64);

macro_rules! dot_tests {
    ($module:ident, $scalar:ty) => {
        mod $module {
            use super::*;
            use vio_math::Vec3;

            #[test]
            fn dot_sums_products_and_is_checked() {
                let vec = |x, y, z| Vec3::<$scalar>::from_rows([[x], [y], [z]]);
                let lhs = vec(1.0, 2.0, 3.0);
                assert_eq!(lhs.checked_dot(&vec(4.0, 5.0, 6.0)), Ok(32.0));
                let error = Err(VioError::NonFiniteInput);
                let nan = vec(<$scalar>::NAN, 0.0, 0.0);
                assert_eq!(nan.checked_dot(&lhs), error);
                assert_eq!(lhs.checked_dot(&nan), error);
                let max = vec(<$scalar>::MAX, 0.0, 0.0);
                assert_eq!(max.checked_dot(&vec(2.0, 0.0, 0.0)), error);
                let half = vec(<$scalar>::MAX, <$scalar>::MAX, 0.0);
                assert_eq!(half.checked_dot(&vec(1.0, 1.0, 0.0)), error);
            }
        }
    };
}

dot_tests!(dot_f32, f32);
dot_tests!(dot_f64, f64);

macro_rules! unit_tests {
    ($module:ident, $scalar:ty) => {
        mod $module {
            use super::*;
            use vio_math::Vec3;

            #[test]
            fn unit_handles_extreme_magnitudes() {
                let vec = |x, y, z| Vec3::<$scalar>::from_rows([[x], [y], [z]]);
                let close = |input: Vec3<$scalar>, expected: [$scalar; 3]| {
                    let unit = input.checked_unit().unwrap();
                    for (row, value) in expected.into_iter().enumerate() {
                        assert!((unit[(row, 0)] - value).abs() <= 4.0 * <$scalar>::EPSILON);
                    }
                };
                let diagonal = <$scalar>::sqrt(0.5);
                close(vec(3.0, 0.0, -4.0), [0.6, 0.0, -0.8]);
                close(
                    vec(<$scalar>::MAX, <$scalar>::MAX, 0.0),
                    [diagonal, diagonal, 0.0],
                );
                let tiny = <$scalar>::from_bits(1);
                close(vec(tiny, 0.0, 0.0), [1.0, 0.0, 0.0]);
                close(vec(-tiny, tiny, 0.0), [-diagonal, diagonal, 0.0]);
            }

            #[test]
            fn unit_rejects_zero_and_non_finite() {
                let vec = |x, y, z| Vec3::<$scalar>::from_rows([[x], [y], [z]]);
                let zero = vec(0.0, -0.0, 0.0).checked_unit();
                assert_eq!(zero, Err(VioError::InvalidParameter));
                for bad in [<$scalar>::NAN, <$scalar>::INFINITY] {
                    let unit = vec(1.0, bad, 0.0).checked_unit();
                    assert_eq!(unit, Err(VioError::NonFiniteInput));
                }
            }
        }
    };
}

unit_tests!(unit_f32, f32);
unit_tests!(unit_f64, f64);
