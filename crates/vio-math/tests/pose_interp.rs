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
