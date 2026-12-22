use vio_cli::{interpolate_ground_truth, relative_pose_error, RpeError, TimedPose};
use vio_math::{Se3, So3, Vec3};

fn sample(timestamp_ns: i64) -> TimedPose {
    let t = timestamp_ns as f64 * 1e-9;
    let initial = So3::exp(&Vec3::from_rows([[0.3], [0.0], [0.0]])).unwrap();
    let spin = So3::exp(&Vec3::from_rows([[0.0], [0.0], [0.4 * t]])).unwrap();
    TimedPose {
        timestamp_ns,
        pose: Se3 {
            rot: initial.compose(&spin).unwrap(),
            trans: Vec3::from_rows([[3.0 * t], [1.0 - t], [2.0]]),
        },
    }
}

#[test]
fn sparse_truth_supplies_the_evaluation_boundary() {
    let truth = [sample(0), sample(4_000_000_000)];
    let estimate = [sample(0), sample(1_000_000_000)];
    let end = estimate[1].timestamp_ns;
    assert_eq!(
        relative_pose_error(&estimate, &truth, end),
        Err(RpeError::EmptyPairs)
    );
    let boundary = interpolate_ground_truth(&truth, &[], end).unwrap().unwrap();
    assert_eq!(boundary.timestamp_ns, end);
    let report = relative_pose_error(&estimate, &[truth[0], boundary], end).unwrap();
    assert!(report.translation_rmse < 1e-12);
    assert!(report.rotation_rmse < 1e-12);
}

#[test]
fn rejects_gap_crossings_and_extrapolation() {
    let truth = [sample(0), sample(4_000_000_000)];
    let gap = 2_000_000_000..4_000_000_000;
    let gaps = std::slice::from_ref(&gap);
    for end in [1_000_000_000, 2_500_000_000] {
        assert_eq!(interpolate_ground_truth(&truth, gaps, end), Ok(None));
    }
    for end in [-1, 4_000_000_001] {
        assert_eq!(interpolate_ground_truth(&truth, &[], end), Ok(None));
    }
    for pose in truth {
        assert_eq!(
            interpolate_ground_truth(&truth, gaps, pose.timestamp_ns),
            Ok(Some(pose))
        );
    }
}

#[test]
fn rejects_invalid_reference_tracks() {
    let pose = sample(0);
    assert_eq!(
        interpolate_ground_truth(&[pose, pose], &[], 0),
        Err(RpeError::NonMonotonicTimestamp)
    );
    let mut invalid = sample(2);
    invalid.pose.trans = Vec3::from_rows([[f64::NAN], [0.0], [0.0]]);
    assert_eq!(
        interpolate_ground_truth(&[pose, invalid], &[], 1),
        Err(RpeError::NonFiniteInput)
    );
}
