#![forbid(unsafe_code)]

use vio_cli::{absolute_trajectory_error, AteAlignment, TimedPose};
use vio_math::{Se3, So3, Vec3};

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
