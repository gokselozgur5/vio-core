#![forbid(unsafe_code)]

use vio_cli::{absolute_trajectory_error, AteAlignment, AteError, TimedPose};
use vio_math::{Se3, So3, Vec3};

fn pose(timestamp_ns: i64, xyz: [f64; 3]) -> TimedPose {
    TimedPose {
        timestamp_ns,
        pose: Se3 {
            rot: So3::identity(),
            trans: Vec3::from_rows(xyz.map(|value| [value])),
        },
    }
}

#[test]
fn matches_hand_evaluated_rmse_and_residuals() {
    let reference = [
        pose(1, [0.0, 0.0, 0.0]),
        pose(2, [1.0, 0.0, 0.0]),
        pose(3, [2.0, 0.0, 0.0]),
    ];
    let estimated = [
        pose(1, [0.0, 0.0, 0.0]),
        pose(2, [1.0, 0.3, 0.4]),
        pose(3, [2.0, 0.0, 0.0]),
    ];
    let report =
        absolute_trajectory_error(&estimated, &reference, AteAlignment::Unaligned).unwrap();
    assert_eq!(report.residuals, vec![0.0, 0.5, 0.0]);
    assert!((report.rmse - (0.25 / 3.0_f64).sqrt()).abs() < 1e-12);
    assert_eq!(report.discarded, 0);
}

#[test]
fn discards_unmatched_samples_and_rejects_an_empty_match() {
    let estimated = [
        pose(0, [0.0, 0.0, 0.0]),
        pose(1, [1.0, 0.0, 0.0]),
        pose(2, [2.0, 0.0, 0.0]),
        pose(3, [3.0, 0.0, 0.0]),
    ];
    let reference = [
        pose(1, [1.0, 0.0, 0.0]),
        pose(2, [2.0, 0.0, 0.0]),
        pose(4, [4.0, 0.0, 0.0]),
    ];
    let report =
        absolute_trajectory_error(&estimated, &reference, AteAlignment::Unaligned).unwrap();
    assert_eq!(report.discarded, 3);
    assert_eq!(report.residuals, vec![0.0, 0.0]);
    assert_eq!(
        absolute_trajectory_error(
            &[pose(0, [0.0, 0.0, 0.0])],
            &[pose(1, [0.0, 0.0, 0.0])],
            AteAlignment::Unaligned
        ),
        Err(AteError::EmptyMatch)
    );
    assert_eq!(
        absolute_trajectory_error(
            &[pose(0, [f64::NAN, 0.0, 0.0])],
            &[pose(0, [0.0, 0.0, 0.0])],
            AteAlignment::Unaligned
        ),
        Err(AteError::NonFiniteInput)
    );
}
