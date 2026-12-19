use vio_math::Vec3;

macro_rules! orientation_test {
    ($name:ident, $scalar:ty) => {
        #[test]
        fn $name() {
            let vector = Vec3::<$scalar>::from_rows;
            let a = vector([[1.0], [2.0], [3.0]]);
            let b = vector([[4.0], [5.0], [6.0]]);
            let expected = vector([[-3.0], [6.0], [-3.0]]);
            assert_eq!(a.skew().unwrap().checked_mul(&b), Ok(expected));
            assert_eq!(a.cross(&b), Ok(expected));

            let ex = vector([[1.0], [0.0], [0.0]]);
            let ey = vector([[0.0], [1.0], [0.0]]);
            let ez = vector([[0.0], [0.0], [1.0]]);
            assert_eq!(ex.cross(&ey), Ok(ez));
        }
    };
}

orientation_test!(orientation_f32, f32);
orientation_test!(orientation_f64, f64);

macro_rules! invariant_and_error_tests {
    ($scalar:ty, $invariants:ident, $nonfinite:ident, $overflow:ident) => {
        #[test]
        fn $invariants() {
            let a = Vec3::<$scalar>::from_rows([[1.0], [2.0], [3.0]]);
            let skew = a.skew().unwrap();
            let negated = skew.into_rows().map(|row| row.map(|value| -value));
            assert_eq!(skew.transpose().into_rows(), negated);
            assert_eq!(a.cross(&a), Ok(Vec3::zeros()));
        }

        #[test]
        fn $nonfinite() {
            let vector = Vec3::<$scalar>::from_rows;
            let finite = vector([[1.0], [2.0], [3.0]]);
            let expected = vio_math::VioError::NonFiniteInput;
            for invalid in [<$scalar>::NAN, <$scalar>::INFINITY, <$scalar>::NEG_INFINITY] {
                let invalid = vector([[1.0], [invalid], [3.0]]);
                assert_eq!(invalid.skew(), Err(expected));
                assert_eq!(invalid.cross(&finite), Err(expected));
                assert_eq!(finite.cross(&invalid), Err(expected));
            }
        }

        #[test]
        fn $overflow() {
            let a = Vec3::<$scalar>::from_rows([[<$scalar>::MAX], [0.0], [0.0]]);
            let b = Vec3::<$scalar>::from_rows([[0.0], [2.0], [0.0]]);
            assert_eq!(a.cross(&b), Err(vio_math::VioError::NonFiniteInput));
        }
    };
}

invariant_and_error_tests!(f32, invariants_f32, nonfinite_f32, overflow_f32);
invariant_and_error_tests!(f64, invariants_f64, nonfinite_f64, overflow_f64);
