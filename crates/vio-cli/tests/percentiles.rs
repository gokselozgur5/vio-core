#![forbid(unsafe_code)]

use vio_cli::{absolute_trajectory_error, AteAlignment, TimedPose};
use vio_math::{Se3, So3, Vec3};

fn track<const N: usize>(offsets: [f64; N]) -> [TimedPose; N] {
    std::array::from_fn(|index| TimedPose {
        timestamp_ns: index as i64,
        pose: Se3 {
            rot: So3::identity(),
            trans: Vec3::from_rows([[offsets[index]], [0.0], [0.0]]),
        },
    })
}

#[test]
fn interpolates_asymmetric_even_residuals_in_sorted_order() {
    let report = absolute_trajectory_error(
        &track([10.0, 1.0, 2.0, 6.0]),
        &track([0.0; 4]),
        AteAlignment::Unaligned,
    )
    .unwrap();
    let summary = report.percentiles().unwrap();

    // Sorted errors [1, 2, 6, 10] have median rank 1.5 and p95 rank 2.85.
    assert_eq!(summary.median, 4.0);
    assert!((summary.p95 - 9.4).abs() < 1e-12);
    assert_eq!(summary.max, 10.0);
    assert_eq!(report.residuals, [10.0, 1.0, 2.0, 6.0]);
}

#[test]
fn returns_the_only_error_at_every_rank() {
    let report =
        absolute_trajectory_error(&track([7.0]), &track([0.0]), AteAlignment::Unaligned).unwrap();
    let summary = report.percentiles().unwrap();

    assert_eq!(summary.median, 7.0);
    assert_eq!(summary.p95, 7.0);
    assert_eq!(summary.max, 7.0);
}
