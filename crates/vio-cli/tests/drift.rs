#![forbid(unsafe_code)]

use vio_cli::{distance_drift, TimedPose};
use vio_math::{Se3, So3, Vec3};

fn track(points: &[[f64; 3]]) -> Vec<TimedPose> {
    let stamps = (0..).map(|second: i64| second * 1_000_000_000);
    stamps
        .zip(points)
        .map(|(timestamp_ns, xyz)| TimedPose {
            timestamp_ns,
            pose: Se3 {
                rot: So3::identity(),
                trans: Vec3::from_rows(xyz.map(|value| [value])),
            },
        })
        .collect()
}

fn assert_planted_drift(mut points: [[f64; 3]; 3]) {
    let reference = track(&points);
    points[2][2] += 0.1;
    let report = distance_drift(&track(&points), &reference, 2.0).unwrap();
    assert_eq!(report.distance_m, 2.0);
    assert_eq!(report.segment_drift_m.len(), 1);
    assert!((report.segment_drift_m[0] - 0.1).abs() < 1e-12);
    assert!((report.drift_ratio - 0.05).abs() < 1e-12);
}

#[test]
fn reports_planted_drift_on_a_straight_track() {
    assert_planted_drift([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]);
}

#[test]
fn measures_a_curved_track_by_path_length_not_chord() {
    assert_planted_drift([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]);
}
