use vio_math::{Matrix, Se3, So3, Vec3};

macro_rules! conjugation {
    ($name:ident, $scalar:ty, $tolerance:expr) => {
        #[test]
        fn $name() {
            let pose = Se3::<$scalar> {
                rot: So3::exp(&Vec3::from_rows([[0.3], [-0.4], [0.2]])).unwrap(),
                trans: Vec3::from_rows([[1.5], [-0.7], [2.0]]),
            };
            let inverse = pose.inverse().unwrap();
            let adjoint = pose.adjoint().unwrap();
            let twists = Matrix::<$scalar, 6, 6>::identity()
                .into_rows()
                .into_iter()
                .chain([[0.1, -0.2, 0.3, -0.4, 0.5, -0.6]]);
            for coordinates in twists {
                let twist = Matrix::from_rows(coordinates.map(|value| [value]));
                let conjugated = pose
                    .compose(&Se3::exp(&twist).unwrap())
                    .unwrap()
                    .compose(&inverse)
                    .unwrap()
                    .log()
                    .unwrap();
                let transported = adjoint.checked_mul(&twist).unwrap();
                for ([actual], [expected]) in transported
                    .into_rows()
                    .into_iter()
                    .zip(conjugated.into_rows())
                {
                    assert!(
                        (actual - expected).abs() < $tolerance,
                        "twist {coordinates:?}: {actual} != {expected}"
                    );
                }
            }
        }
    };
}

conjugation!(conjugation_f32, f32, 2e-6);
conjugation!(conjugation_f64, f64, 1e-12);
