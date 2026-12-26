use core::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4};
use vio_math::{Matrix, Se3, So3, Vec3};

fn close(actual: Se3<f64>, rot: So3<f64>, trans: [f64; 3]) {
    let actual_rot = actual.rot.matrix().into_rows();
    let pairs = actual_rot.iter().zip(rot.matrix().into_rows());
    for (a, b) in pairs.flat_map(|(a, b)| a.iter().copied().zip(b)) {
        assert!((a - b).abs() < 1e-12, "rotation {a} != {b}");
    }
    for ([a], b) in actual.trans.into_rows().into_iter().zip(trans) {
        assert!((a - b).abs() < 1e-12, "translation {a} != {b}");
    }
}

fn turn_z(angle: f64) -> So3<f64> {
    So3::exp(&Vec3::from_rows([[0.0], [0.0], [angle]])).unwrap()
}

fn quarter_turn() -> Se3<f64> {
    Se3 {
        rot: turn_z(FRAC_PI_2),
        trans: Matrix::from_rows([[1.0], [1.0], [0.0]]),
    }
}

#[test]
fn midpoint_follows_the_coupled_turn() {
    let mid = Se3::identity().interpolate(&quarter_turn(), 0.5).unwrap();
    let h = FRAC_1_SQRT_2;
    close(mid, turn_z(FRAC_PI_4), [h, 1.0 - h, 0.0]);
}

fn start() -> Se3<f64> {
    Se3 {
        rot: So3::exp(&Vec3::from_rows([[FRAC_PI_2], [0.0], [0.0]])).unwrap(),
        trans: Matrix::from_rows([[2.0], [3.0], [4.0]]),
    }
}

#[test]
fn midpoint_from_a_non_identity_start_is_a_right_update() {
    let end = start().compose(&quarter_turn()).unwrap();
    let mid = start().interpolate(&end, 0.5).unwrap();
    let h = FRAC_1_SQRT_2;
    let rot = start().rot.compose(&turn_z(FRAC_PI_4)).unwrap();
    close(mid, rot, [2.0 + h, 3.0, 5.0 - h]);
}

#[test]
fn fractions_zero_and_one_return_the_endpoints() {
    let end = start().compose(&quarter_turn()).unwrap();
    for (fraction, pose) in [(0.0, start()), (1.0, end)] {
        let actual = start().interpolate(&end, fraction).unwrap();
        close(actual, pose.rot, pose.trans.into_rows().map(|[x]| x));
    }
}

#[test]
fn two_half_increments_recover_the_full_motion() {
    let end = start().compose(&quarter_turn()).unwrap();
    let mid = start().interpolate(&end, 0.5).unwrap();
    let half = start().inverse().unwrap().compose(&mid).unwrap();
    let full = start().compose(&half).unwrap().compose(&half).unwrap();
    close(full, end.rot, end.trans.into_rows().map(|[x]| x));
}

mod single {
    use core::f32::consts::{FRAC_1_SQRT_2 as H, FRAC_PI_2, FRAC_PI_4};
    use vio_math::{Matrix, Se3, So3};

    // Inputs reach 5, where one f32 step is 4.8e-7: this allows about four such
    // rounding steps and stays far below any wrong pose.
    const TOLERANCE: f32 = 2e-6;

    fn pose(turn: [f32; 3], trans: [f32; 3]) -> Se3<f32> {
        Se3 {
            rot: So3::exp(&Matrix::from_rows(turn.map(|x| [x]))).unwrap(),
            trans: Matrix::from_rows(trans.map(|x| [x])),
        }
    }

    fn close(actual: Se3<f32>, expected: Se3<f32>) {
        let rows = actual.rot.matrix().into_rows().into_iter();
        let rot = rows.zip(expected.rot.matrix().into_rows());
        let trans = actual.trans.into_rows().into_iter();
        let trans = trans.zip(expected.trans.into_rows());
        let rot = rot.flat_map(|(a, b)| a.into_iter().zip(b));
        for (a, b) in rot.chain(trans.map(|([a], [b])| (a, b))) {
            assert!((a - b).abs() < TOLERANCE, "{a} != {b}");
        }
    }

    #[test]
    fn midpoints_and_endpoints_hold_in_f32() {
        let quarter = pose([0.0, 0.0, FRAC_PI_2], [1.0, 1.0, 0.0]);
        let tilted = pose([FRAC_PI_2, 0.0, 0.0], [2.0, 3.0, 4.0]);
        let identity_mid = [H, 1.0 - H, 0.0];
        let tilted_mid = [2.0 + H, 3.0, 5.0 - H];
        for (start, trans) in [(Se3::identity(), identity_mid), (tilted, tilted_mid)] {
            let end = start.compose(&quarter).unwrap();
            let turn = pose([0.0, 0.0, FRAC_PI_4], [0.0; 3]).rot;
            let rot = start.rot.compose(&turn).unwrap();
            let expected = Se3 {
                rot,
                ..pose([0.0; 3], trans)
            };
            for (fraction, expected) in [(0.0, start), (0.5, expected), (1.0, end)] {
                close(start.interpolate(&end, fraction).unwrap(), expected);
            }
        }
    }
}
