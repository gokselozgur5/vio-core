#![forbid(unsafe_code)]

use vio_cli::{align_rigid, AlignError, TimedPose};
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
    let recovered = fit.rot.matrix().into_rows();
    let expected = planted.rot.matrix().into_rows();
    for (actual, wanted) in recovered
        .into_iter()
        .flatten()
        .zip(expected.into_iter().flatten())
    {
        assert!((actual - wanted).abs() < 1e-9);
    }
    for ([actual], [wanted]) in fit
        .trans
        .into_rows()
        .into_iter()
        .zip(planted.trans.into_rows())
    {
        assert!((actual - wanted).abs() < 1e-9);
    }
}

#[test]
fn rejects_unobservable_correspondences_and_reflected_solutions() {
    let line: Vec<_> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        .map(pose)
        .into();
    assert_eq!(align_rigid(&line, &line), Err(AlignError::Unobservable));
    let source: Vec<_> = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    .map(pose)
    .into();
    let mirrored: Vec<_> = source
        .iter()
        .map(|sample| {
            let [[x], [y], [z]] = sample.pose.trans.into_rows();
            pose([-x, y, z])
        })
        .collect();
    let fit = align_rigid(&source, &mirrored).unwrap();
    let rows = fit.rot.matrix().into_rows();
    let det = rows[0][0] * (rows[1][1] * rows[2][2] - rows[1][2] * rows[2][1])
        - rows[0][1] * (rows[1][0] * rows[2][2] - rows[1][2] * rows[2][0])
        + rows[0][2] * (rows[1][0] * rows[2][1] - rows[1][1] * rows[2][0]);
    assert!(det > 0.0, "{det}");
}
