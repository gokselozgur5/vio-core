#![forbid(unsafe_code)]

use vio_math::Matrix;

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
        }
    };
}

access_tests!(access_f32, f32);
access_tests!(access_f64, f64);
