#![forbid(unsafe_code)]

use vio_cli::{relative_pose_error, RpeError, TimedPose};
use vio_math::{Se3, So3, Vec3};

fn pose(timestamp_ns: i64, xyz: [f64; 3], rotvec: [f64; 3]) -> TimedPose {
    TimedPose {
        timestamp_ns,
        pose: Se3 {
            rot: So3::exp(&Vec3::from_rows(rotvec.map(|value| [value]))).unwrap(),
            trans: Vec3::from_rows(xyz.map(|value| [value])),
        },
    }
}

fn transform_track(track: &[TimedPose], rigid: &Se3<f64>) -> Vec<TimedPose> {
    track
        .iter()
        .map(|sample| TimedPose {
            timestamp_ns: sample.timestamp_ns,
            pose: rigid.compose(&sample.pose).unwrap(),
        })
        .collect()
}

#[test]
fn matches_known_pair_errors_and_stays_invariant_to_a_rigid_transform() {
    let reference = [
        pose(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        pose(1, [1.0, 0.0, 0.0], [0.0, 0.0, 0.5]),
    ];
    let estimated = [
        pose(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        pose(1, [1.0, 0.3, 0.4], [0.0, 0.0, 0.7]),
    ];
    let report = relative_pose_error(&estimated, &reference, 1).unwrap();
    assert!((report.translation_residuals[0] - 0.5).abs() < 1e-12);
    assert!((report.rotation_residuals[0] - 0.2).abs() < 1e-12);
    let rigid = Se3 {
        rot: So3::exp(&Vec3::from_rows([[0.2], [-0.1], [0.3]])).unwrap(),
        trans: Vec3::from_rows([[1.5], [-0.7], [0.4]]),
    };
    let moved = transform_track(&estimated, &rigid);
    let transformed = relative_pose_error(&moved, &reference, 1).unwrap();
    assert!((transformed.translation_residuals[0] - 0.5).abs() < 1e-9);
    assert!((transformed.rotation_residuals[0] - 0.2).abs() < 1e-9);
}

#[test]
fn rejects_a_zero_interval_and_skips_missing_measurements() {
    let track = [
        pose(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        pose(1, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        pose(3, [3.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
    ];
    assert_eq!(
        relative_pose_error(&track, &track, 0),
        Err(RpeError::ZeroInterval)
    );
    let report = relative_pose_error(&track, &track, 1).unwrap();
    assert_eq!(report.translation_residuals, vec![0.0]);
    assert_eq!(report.rotation_residuals, vec![0.0]);
    assert_eq!(report.skipped, 2);
}

#[test]
fn rejects_a_negative_interval() {
    let track = [0, 1, 2, 3].map(|ns| pose(ns, [ns as f64, 0.0, 0.0], [0.0; 3]));
    assert_eq!(
        relative_pose_error(&track, &track, -1),
        Err(RpeError::ZeroInterval)
    );
    assert!(relative_pose_error(&track, &track, 1).is_ok());
}
