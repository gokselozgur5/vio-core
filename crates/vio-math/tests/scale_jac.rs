use vio_math::{Matrix, Sim3, So3, Vec3};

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
