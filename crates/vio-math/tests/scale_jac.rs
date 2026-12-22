use vio_math::{Matrix, Se3, Sim3, So3, Vec3};

const STEP: f64 = 1e-5;

fn fixture(scale: f64) -> (Sim3<f64>, Vec3<f64>) {
    let sim = Sim3 {
        scale,
        rot: So3::exp(&Vec3::from_rows([[0.2], [-0.4], [0.7]])).unwrap(),
        trans: Vec3::from_rows([[0.6], [-1.1], [2.3]]),
    };
    (sim, Vec3::from_rows([[0.8], [-1.3], [0.4]]))
}

fn compare<const N: usize>(jacobian: [[f64; 7]; 3], act: impl Fn(&Matrix<f64, N, 1>) -> Vec3<f64>) {
    for column in 0..N {
        let mut delta = [[0.0]; N];
        delta[column][0] = STEP;
        let plus = act(&Matrix::from_rows(delta)).into_rows();
        delta[column][0] = -STEP;
        let minus = act(&Matrix::from_rows(delta)).into_rows();
        for row in 0..3 {
            let numerical = (plus[row][0] - minus[row][0]) / (2.0 * STEP);
            let analytic = jacobian[row][column];
            assert!(
                (analytic - numerical).abs() < 1e-6,
                "entry ({row}, {column}): {analytic} versus {numerical}"
            );
        }
    }
}

#[test]
fn nonunit_similarity_matches_all_seven_right_perturbations() {
    let (sim, point) = fixture(2.4);
    compare(sim.act_jacobian(&point).unwrap().into_rows(), |delta| {
        let step = Sim3::<f64>::exp(delta).unwrap();
        sim.compose(&step).unwrap().act(&point).unwrap()
    });
}

#[test]
fn unit_scale_rigid_columns_match_se3() {
    let (sim, point) = fixture(1.0);
    let pose = Se3 {
        rot: sim.rot,
        trans: sim.trans,
    };
    compare(sim.act_jacobian(&point).unwrap().into_rows(), |delta| {
        pose.compose(&Se3::exp(delta).unwrap())
            .unwrap()
            .act(&point)
            .unwrap()
    });
}

#[test]
fn jacobian_preserves_scale_and_nonfinite_error_contracts() {
    use vio_math::VioError;

    let (mut sim, point) = fixture(0.0);
    assert_eq!(sim.act_jacobian(&point), Err(VioError::InvalidParameter));
    sim.scale = f64::INFINITY;
    assert_eq!(sim.act_jacobian(&point), Err(VioError::NonFiniteInput));
    sim.scale = 2.4;
    let invalid = Vec3::from_rows([[0.8], [f64::NAN], [0.4]]);
    assert_eq!(sim.act_jacobian(&invalid), Err(VioError::NonFiniteInput));
}
