use vio_math::{Matrix, Se3, So3, Vec3, VioError};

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

#[test]
fn pure_translation_couples_rotation_into_translation() {
    let pose = Se3::<f64> {
        trans: Vec3::from_rows([[2.0], [-3.0], [4.0]]),
        ..Se3::identity()
    };
    let spin = Matrix::from_rows([[0.0], [0.0], [0.0], [0.0], [0.0], [1.0]]);
    let transported = pose.adjoint().unwrap().checked_mul(&spin).unwrap();
    assert_eq!(
        transported.into_rows(),
        [[-3.0], [-2.0], [0.0], [0.0], [0.0], [1.0]]
    );
}

#[test]
fn inverse_pose_adjoint_reverses_transport() {
    let pose = Se3::<f64> {
        rot: So3::exp(&Vec3::from_rows([[0.3], [-0.4], [0.2]])).unwrap(),
        trans: Vec3::from_rows([[1.5], [-0.7], [2.0]]),
    };
    let adjoint = pose.adjoint().unwrap();
    let inverse = pose.inverse().unwrap().adjoint().unwrap();
    let identity = Matrix::<f64, 6, 6>::identity().into_rows();
    for product in [adjoint.checked_mul(&inverse), inverse.checked_mul(&adjoint)] {
        for (row, expected) in product.unwrap().into_rows().into_iter().zip(identity) {
            for (actual, expected) in row.into_iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }
}

macro_rules! invalid_adjoint {
    ($name:ident, $scalar:ty, $angle:expr) => {
        #[test]
        fn $name() {
            let rot = So3::exp(&Vec3::from_rows([[0.0], [0.0], [$angle]])).unwrap();
            for translation in [
                [<$scalar>::NAN, 0.0, 0.0],
                [0.0, <$scalar>::INFINITY, 0.0],
                // The third row of [t]x times the second column of R overflows.
                [<$scalar>::MAX, <$scalar>::MAX, 0.0],
            ] {
                let pose = Se3::<$scalar> {
                    rot,
                    trans: Vec3::from_rows(translation.map(|value| [value])),
                };
                assert_eq!(pose.adjoint(), Err(VioError::NonFiniteInput));
            }
        }
    };
}

invalid_adjoint!(invalid_adjoint_f32, f32, core::f32::consts::FRAC_PI_4);
invalid_adjoint!(invalid_adjoint_f64, f64, core::f64::consts::FRAC_PI_4);
