use vio_math::{Matrix, So3, Vec3};

#[test]
fn identity_and_positive_basis_quarter_turns() {
    let identity = So3::exp(&Vec3::<f64>::zeros()).unwrap();
    assert_eq!(identity.matrix(), Matrix::identity());

    let expected = [
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    ];
    for (axis, expected) in expected.into_iter().enumerate() {
        let mut vector = [[0.0]; 3];
        vector[axis][0] = core::f64::consts::FRAC_PI_2;
        let rotation = Vec3::from_rows(vector);
        let double = So3::exp(&rotation).unwrap().matrix().into_rows();
        let single = So3::exp(&Vec3::from_rows(vector.map(|[x]| [x as f32])))
            .unwrap()
            .matrix()
            .into_rows();
        for (i, j) in (0..3).flat_map(|i| (0..3).map(move |j| (i, j))) {
            assert!((double[i][j] - expected[i][j]).abs() < 1e-14);
            assert!((f64::from(single[i][j]) - expected[i][j]).abs() < 2e-7);
        }
    }
}
