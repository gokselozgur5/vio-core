#![forbid(unsafe_code)]

use vio_cli::{absolute_trajectory_error, AlignError, AteAlignment, AteError, TimedPose};
use vio_math::{Se3, Sim3, So3, Vec3};

const REFERENCE: [[f64; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];

/// `REFERENCE` rotated 90 degrees about z and shifted by (5, 0, 0).
const MOVED: [[f64; 3]; 4] = [
    [5.0, 0.0, 0.0],
    [5.0, 1.0, 0.0],
    [4.0, 0.0, 0.0],
    [5.0, 0.0, 1.0],
];

fn track(points: [[f64; 3]; 4]) -> [TimedPose; 4] {
    std::array::from_fn(|index| TimedPose {
        timestamp_ns: index as i64,
        pose: Se3 {
            rot: So3::identity(),
            trans: Vec3::from_rows(points[index].map(|value| [value])),
        },
    })
}

#[test]
fn rotated_and_shifted_copy_has_no_error() {
    let report =
        absolute_trajectory_error(&track(MOVED), &track(REFERENCE), AteAlignment::Rigid).unwrap();
    assert!(report.rmse < 1e-9, "rmse {}", report.rmse);
    assert_eq!(report.alignment, AteAlignment::Rigid);
    assert_eq!(report.transform.scale, 1.0);
}

#[test]
fn scaled_copy_reports_the_scale_applied_to_the_estimate() {
    let doubled = REFERENCE.map(|point| point.map(|value| 2.0 * value));
    let report =
        absolute_trajectory_error(&track(doubled), &track(REFERENCE), AteAlignment::Similarity)
            .unwrap();
    assert!(report.rmse < 1e-9, "rmse {}", report.rmse);
    assert_eq!(report.alignment, AteAlignment::Similarity);
    assert!((report.transform.scale - 0.5).abs() < 1e-12);
}

#[test]
fn without_alignment_the_change_of_frame_stays_in_the_error() {
    let report =
        absolute_trajectory_error(&track(MOVED), &track(REFERENCE), AteAlignment::Unaligned)
            .unwrap();
    assert!((report.rmse - 21.0_f64.sqrt()).abs() < 1e-12);
    assert_eq!(report.transform, Sim3::identity());
}

#[test]
fn collinear_tracks_return_a_typed_error() {
    let line = track([0.0, 1.0, 2.0, 3.0].map(|x| [x, 0.0, 0.0]));
    for alignment in [AteAlignment::Rigid, AteAlignment::Similarity] {
        assert_eq!(
            absolute_trajectory_error(&line, &line, alignment),
            Err(AteError::Alignment(AlignError::Unobservable))
        );
    }
}

#[test]
fn heading_keeps_a_tilt_in_the_error() {
    // `REFERENCE` rotated 90 degrees about x.
    let tilted = track([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ]);
    let reference = track(REFERENCE);
    let report = absolute_trajectory_error(&tilted, &reference, AteAlignment::Heading).unwrap();
    assert!(
        (report.rmse - 0.831254).abs() < 1e-6,
        "rmse {}",
        report.rmse
    );
    assert_eq!(report.alignment, AteAlignment::Heading);
    assert_eq!(report.transform.scale, 1.0);
    let rigid = absolute_trajectory_error(&tilted, &reference, AteAlignment::Rigid).unwrap();
    assert!(rigid.rmse < 1e-9, "rmse {}", rigid.rmse);
}

#[test]
fn heading_removes_a_turn_about_z() {
    let report =
        absolute_trajectory_error(&track(MOVED), &track(REFERENCE), AteAlignment::Heading).unwrap();
    assert!(report.rmse < 1e-9, "rmse {}", report.rmse);
}

#[test]
fn vertical_track_has_no_heading() {
    let line = track([0.0, 1.0, 2.0, 3.0].map(|z| [0.0, 0.0, z]));
    assert_eq!(
        absolute_trajectory_error(&line, &line, AteAlignment::Heading),
        Err(AteError::Alignment(AlignError::Unobservable))
    );
}

fn poses(count: usize, point: impl Fn(usize) -> [f64; 3]) -> Vec<TimedPose> {
    (0..count)
        .map(|index| TimedPose {
            timestamp_ns: index as i64,
            pose: Se3 {
                rot: So3::identity(),
                trans: Vec3::from_rows(point(index).map(|value| [value])),
            },
        })
        .collect()
}

#[test]
fn vertical_track_away_from_the_origin_has_no_heading() {
    for count in [3, 7, 100] {
        let estimate = poses(count, |z| [0.1, 0.0, z as f64]);
        let reference = poses(count, |z| [0.0, 0.1, z as f64]);
        assert_eq!(
            absolute_trajectory_error(&estimate, &reference, AteAlignment::Heading),
            Err(AteError::Alignment(AlignError::Unobservable)),
            "{count} poses"
        );
    }
}

#[test]
fn small_horizontal_motion_far_from_the_origin_has_a_heading() {
    let line = poses(100, |i| {
        let x = if i % 2 == 0 { 1000.0 } else { 1000.001 };
        [x, 0.0, i as f64]
    });
    let report = absolute_trajectory_error(&line, &line, AteAlignment::Heading).unwrap();
    assert!(report.rmse < 1e-9, "rmse {}", report.rmse);
}
