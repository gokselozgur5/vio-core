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
