#![forbid(unsafe_code)]

use vio_cli::{align_rigid, align_similarity, TimedPose};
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
