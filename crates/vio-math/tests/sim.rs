use vio_math::{Matrix, Se3, Sim3, So3, Vec3, VioError};

fn close<const N: usize>(actual: Matrix<f64, N, 1>, expected: [f64; N]) {
    for ([actual], expected) in actual.into_rows().into_iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }
}

fn point(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|x| [x]))
}

fn independent_act(sim: Sim3<f64>, sample: [f64; 3]) -> [f64; 3] {
    let r = sim.rot.matrix().into_rows();
    let t = sim.trans.into_rows();
    core::array::from_fn(|i| {
        sim.scale * (r[i][0] * sample[0] + r[i][1] * sample[1] + r[i][2] * sample[2]) + t[i][0]
    })
}

#[test]
fn composition_and_inverse_match_independent_actions() {
    let sim = Sim3 {
        scale: 2.0,
        rot: So3::exp(&point([0.0, 0.0, core::f64::consts::FRAC_PI_2])).unwrap(),
        trans: point([1.0, 2.0, 3.0]),
    };
    let sample = [4.0, -1.0, 2.0];
    close(
        sim.act(&point(sample)).unwrap(),
        independent_act(sim, sample),
    );
    let shift = Sim3 {
        scale: 0.5,
        rot: So3::identity(),
        trans: point([2.0, -1.0, 4.0]),
    };
    let composed = sim.compose(&shift).unwrap().act(&point(sample)).unwrap();
    close(
        composed,
        independent_act(sim, independent_act(shift, sample)),
    );
    let mapped = point(independent_act(sim, sample));
    close(sim.inverse().unwrap().act(&mapped).unwrap(), sample);
}

#[test]
fn exponential_log_round_trip_matches_independent_action() {
    let tangent = [0.4, -0.3, 0.2, 0.1, -0.2, 0.3, core::f64::consts::LN_2];
    let sim = Sim3::<f64>::exp(&Matrix::from_rows(tangent.map(|x| [x]))).unwrap();
    close(sim.log().unwrap(), tangent);
    let sample = [4.0, -1.0, 2.0];
    close(
        sim.act(&point(sample)).unwrap(),
        independent_act(sim, sample),
    );
}

#[test]
fn unit_scale_matches_se3_and_nonpositive_scales_fail() {
    let rigid = [0.4, -0.3, 0.2, 0.1, -0.2, 0.3];
    let pose = Se3::exp(&Matrix::from_rows(rigid.map(|x| [x]))).unwrap();
    let tangent = [0.4, -0.3, 0.2, 0.1, -0.2, 0.3, 0.0];
    let sim = Sim3::<f64>::exp(&Matrix::from_rows(tangent.map(|x| [x]))).unwrap();
    let sample = point([4.0, -1.0, 2.0]);
    let expected = pose.act(&sample).unwrap().into_rows().map(|[value]| value);
    close(sim.act(&sample).unwrap(), expected);
    close(sim.log().unwrap(), tangent);
    for scale in [0.0, -1.0] {
        let invalid = Sim3 { scale, ..sim };
        assert_eq!(invalid.act(&sample), Err(VioError::InvalidParameter));
        assert_eq!(invalid.compose(&sim), Err(VioError::InvalidParameter));
        assert_eq!(invalid.inverse(), Err(VioError::InvalidParameter));
        assert_eq!(invalid.log(), Err(VioError::InvalidParameter));
    }
}

#[test]
fn small_log_scale_round_trip_recovers_translation() {
    for sigma in [1e-8, 1e-16] {
        let tangent = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, sigma];
        let sim = Sim3::<f64>::exp(&Matrix::from_rows(tangent.map(|x| [x]))).unwrap();
        close(sim.log().unwrap(), tangent);
    }
}

#[test]
fn small_angle_small_scale_round_trip_recovers_tangent() {
    for (angle, sigma) in [
        (1e-8, 1e-16),
        (1e-6, 1e-16),
        (1e-5, 1e-16),
        (9.99e-4, 1e-4),
        (1e-3, 1e-4),
    ] {
        let tangent = [0.4, -0.3, 0.2, angle, 0.0, 0.0, sigma];
        let sim = Sim3::<f64>::exp(&Matrix::from_rows(tangent.map(|x| [x]))).unwrap();
        close(sim.log().unwrap(), tangent);
    }
}
