use vio_math::{Matrix, Se3, So3, Vec3};

#[test]
fn translated_pose_induces_covariance_cross_terms() {
    let pose = Se3::<f64> {
        trans: Vec3::from_rows([[2.0], [-3.0], [4.0]]),
        ..Se3::identity()
    };
    let mut diagonal = [[0.0; 6]; 6];
    for (index, row) in diagonal.iter_mut().enumerate() {
        row[index] = 1.0;
    }
    let transported = pose
        .transport_covariance(&Matrix::from_rows(diagonal))
        .unwrap()
        .into_rows();

    // For identity rotation, unit diagonal covariance, the cross block is [t]x.
    // A missing translation coupling would leave every cross term at zero.
    let coupling = [[0.0, -4.0, -3.0], [4.0, 0.0, -2.0], [3.0, 2.0, 0.0]];
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(transported[i][j + 3], coupling[i][j]);
            assert_eq!(transported[j + 3][i], coupling[i][j]);
        }
    }
    assert_eq!(transported[0][0], 26.0);
    assert_eq!(transported[5][5], 1.0);
}

macro_rules! inverse_recovery {
    ($name:ident, $scalar:ty, $tolerance:expr) => {
        #[test]
        fn $name() {
            let pose = Se3::<$scalar> {
                rot: So3::exp(&Vec3::from_rows([[0.3], [-0.4], [0.2]])).unwrap(),
                trans: Vec3::from_rows([[1.5], [-0.7], [2.0]]),
            };
            let mut diagonal = [[0.0; 6]; 6];
            for (index, variance) in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0].into_iter().enumerate() {
                diagonal[index][index] = variance;
            }
            let original = Matrix::<$scalar, 6, 6>::from_rows(diagonal);
            let transported = pose.transport_covariance(&original).unwrap();
            assert_eq!(transported, transported.transpose());
            let recovered = pose
                .inverse()
                .unwrap()
                .transport_covariance(&transported)
                .unwrap();
            assert_eq!(recovered, recovered.transpose());
            for (actual, expected) in recovered
                .into_rows()
                .into_iter()
                .flatten()
                .zip(original.into_rows().into_iter().flatten())
            {
                assert!((actual - expected).abs() < $tolerance);
            }
        }
    };
}

inverse_recovery!(inverse_recovery_f32, f32, 2e-5);
inverse_recovery!(inverse_recovery_f64, f64, 1e-12);
