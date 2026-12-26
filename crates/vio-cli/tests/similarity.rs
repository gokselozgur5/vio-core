#![forbid(unsafe_code)]

use vio_cli::{align_rigid, align_similarity, AlignError, TimedPose};
use vio_math::{Se3, So3, Vec3};

const PLANAR: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

fn pose(xyz: [f64; 3]) -> TimedPose {
    TimedPose {
        timestamp_ns: 0,
        pose: Se3 {
            rot: So3::identity(),
            trans: Vec3::from_rows(xyz.map(|value| [value])),
        },
    }
}

fn distance(a: Vec3<f64>, b: Vec3<f64>) -> f64 {
    let pairs = a.into_rows().into_iter().zip(b.into_rows());
    pairs.map(|([x], [y])| (x - y).powi(2)).sum::<f64>().sqrt()
}

#[test]
fn recovers_planted_scale_that_a_rigid_fit_cannot() {
    let source = PLANAR.map(pose);
    let target = PLANAR.map(|point| pose(point.map(|value| 2.0 * value)));
    let similar = align_similarity(&source, &target).unwrap();
    let rigid = align_rigid(&source, &target).unwrap();
    assert!((similar.scale - 2.0).abs() < 1e-12, "{}", similar.scale);
    let mut rigid_residual = 0.0;
    for (from, to) in source.iter().zip(&target) {
        let mapped = similar.act(&from.pose.trans).unwrap();
        assert!(distance(mapped, to.pose.trans) < 1e-12);
        rigid_residual += distance(rigid.act(&from.pose.trans).unwrap(), to.pose.trans);
    }
    assert!(rigid_residual > 0.1, "{rigid_residual}");
}

fn assert_both_reject(source: &[[f64; 3]], target: &[[f64; 3]], expected: AlignError) {
    let source: Vec<_> = source.iter().copied().map(pose).collect();
    let target: Vec<_> = target.iter().copied().map(pose).collect();
    assert_eq!(align_similarity(&source, &target), Err(expected));
    assert_eq!(align_rigid(&source, &target), Err(expected));
}

#[test]
fn rejects_degenerate_input_like_the_rigid_fit() {
    let line = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]];
    assert_both_reject(&line, &line, AlignError::Unobservable);
    assert_both_reject(&[[1.0; 3]; 3], &PLANAR, AlignError::Unobservable);
    assert_both_reject(&PLANAR, &PLANAR[..2], AlignError::LengthMismatch);
    assert_both_reject(&PLANAR[..2], &PLANAR[..2], AlignError::TooFewPoses);
    let mut broken = PLANAR;
    broken[1][2] = f64::NAN;
    assert_both_reject(&broken, &PLANAR, AlignError::NonFiniteInput);
    assert_both_reject(&PLANAR, &broken, AlignError::NonFiniteInput);
}

#[test]
fn rejects_collinear_tracks_with_rounded_coordinates() {
    for n in [3, 4, 5, 10] {
        let line: Vec<_> = (0..n)
            .map(|i| [0.1, 0.2, 0.3].map(|step| f64::from(i) * step))
            .collect();
        assert_both_reject(&line, &line, AlignError::Unobservable);
    }
}
