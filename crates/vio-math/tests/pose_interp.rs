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
