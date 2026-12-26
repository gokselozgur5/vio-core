#![forbid(unsafe_code)]

use vio_cli::{distance_drift, DriftError, TimedPose};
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

#[test]
fn skips_a_stationary_track_and_rejects_invalid_distances() {
    let still = track(&[[1.0, 2.0, 3.0]; 3]);
    assert_eq!(
        distance_drift(&still, &still, 2.0),
        Err(DriftError::NoSegments)
    );
    for distance_m in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            distance_drift(&still, &still, distance_m),
            Err(DriftError::InvalidDistance)
        );
    }
}

#[test]
fn divides_by_the_traveled_length_when_a_segment_overshoots() {
    let reference = track(&[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [4.0, 0.0, 0.0]]);
    let estimated = track(&[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [4.0, 0.2, 0.0]]);
    let report = distance_drift(&estimated, &reference, 2.0).unwrap();
    assert_eq!(report.distance_m, 2.0);
    assert_eq!(report.segment_drift_m.len(), 1);
    assert!((report.drift_ratio - 0.05).abs() < 1e-12);
}

#[test]
fn compares_motion_in_the_body_frame_of_each_start() {
    let reference = track(&[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]);
    let rigid = Se3 {
        rot: So3::exp(&Vec3::from_rows([[0.2], [-0.1], [0.3]])).unwrap(),
        trans: Vec3::from_rows([[1.5], [-0.7], [0.4]]),
    };
    let mut estimated = reference.clone();
    for sample in &mut estimated {
        sample.pose = rigid.compose(&sample.pose).unwrap();
    }
    let report = distance_drift(&estimated, &reference, 1.0).unwrap();
    assert!(report.segment_drift_m[0] < 1e-12);
}

#[test]
fn measures_the_reference_path_across_estimate_gaps() {
    let reference = track(&[
        [0.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [3.0, 4.0, 0.0],
        [0.0, 4.0, 0.0],
    ]);
    let mut estimated = vec![reference[0], reference[3]];
    estimated[1].pose.trans = Vec3::from_rows([[0.0], [4.0], [1.0]]);
    for distance_m in [10.0, 4.0] {
        let report = distance_drift(&estimated, &reference, distance_m).unwrap();
        assert_eq!(report.segment_drift_m.len(), 1);
        assert!((report.segment_drift_m[0] - 1.0).abs() < 1e-12);
        assert!((report.drift_ratio - 0.1).abs() < 1e-12);
    }
}

#[test]
fn counts_one_segment_start_per_standstill() {
    for standing in [0_u32, 1000] {
        let drive = (0..=10).map(|step| [f64::from(step), 0.0, 0.0]);
        let mut points: Vec<_> = (0..standing).map(|_| [0.0; 3]).chain(drive).collect();
        let reference = track(&points);
        for point in &mut points {
            if point[0] > 2.0 {
                point[0] = 2.0 + (point[0] - 2.0) * 1.1;
            }
        }
        let report = distance_drift(&track(&points), &reference, 2.0).unwrap();
        assert_eq!(report.segment_drift_m.len(), 9);
        assert!((report.drift_ratio - 1.5 / 18.0).abs() < 1e-12);
        assert_eq!(report.skipped, 2);
    }
}

#[test]
fn counts_skipped_starts_and_discarded_samples_of_both_tracks() {
    let reference = track(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]);
    let report = distance_drift(&reference, &reference, 2.0).unwrap();
    assert_eq!((report.skipped, report.discarded), (2, 0));
    let estimated = [reference[0], reference[2]];
    let report = distance_drift(&estimated, &reference, 2.0).unwrap();
    assert_eq!((report.skipped, report.discarded), (1, 1));
}

#[test]
fn skips_starts_whose_path_to_the_last_matched_pair_is_short() {
    let points: Vec<_> = (0..=10).map(|step| [f64::from(step), 0.0, 0.0]).collect();
    let report = distance_drift(&track(&points[..4]), &track(&points), 2.0).unwrap();
    assert_eq!(report.segment_drift_m.len(), 2);
    assert_eq!((report.skipped, report.discarded), (2, 7));
}

#[test]
fn finds_every_full_segment_of_tenth_meter_steps() {
    // (origin, poses, segments, skipped)
    for (origin, poses, segments, skipped) in [(0.0, 15, 5, 10), (1000.0, 21, 11, 10)] {
        let points: Vec<_> = (0..poses)
            .map(|step| [origin + f64::from(step) / 10.0, 0.0, 0.0])
            .collect();
        let reference = track(&points);
        let report = distance_drift(&reference, &reference, 1.0).unwrap();
        assert_eq!(report.segment_drift_m.len(), segments);
        assert_eq!(report.skipped, skipped);
    }
}
