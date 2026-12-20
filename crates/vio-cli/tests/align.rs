#![forbid(unsafe_code)]

use vio_cli::{align_rigid, TimedPose};
use vio_math::{Se3, So3, Vec3};

fn pose(xyz: [f64; 3]) -> TimedPose {
    TimedPose {
        timestamp_ns: 0,
        pose: Se3 {
            rot: So3::identity(),
            trans: Vec3::from_rows(xyz.map(|value| [value])),
        },
    }
}

#[test]
fn recovers_planted_rotation_and_translation_at_unit_scale() {
    let source: Vec<_> = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.5],
    ]
    .map(pose)
    .into();
    let planted = Se3 {
        rot: So3::exp(&Vec3::from_rows([[0.3], [-0.4], [0.2]])).unwrap(),
        trans: Vec3::from_rows([[1.5], [-0.7], [0.4]]),
    };
    let reference: Vec<_> = source
        .iter()
        .map(|sample| TimedPose {
            timestamp_ns: sample.timestamp_ns,
            pose: planted.compose(&sample.pose).unwrap(),
        })
        .collect();
    let fit = align_rigid(&source, &reference).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let actual = fit.rot.matrix().into_rows()[i][j];
            let expected = planted.rot.matrix().into_rows()[i][j];
            assert!((actual - expected).abs() < 1e-9);
        }
        let actual = fit.trans.into_rows()[i][0];
        let expected = planted.trans.into_rows()[i][0];
        assert!((actual - expected).abs() < 1e-9);
    }
}
