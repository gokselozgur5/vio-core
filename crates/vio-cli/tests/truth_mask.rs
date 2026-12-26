use vio_cli::{
    mask_by_truth, relative_pose_error, relative_pose_error_within_islands, RpeError, TimedPose,
    TruthMaskError,
};
use vio_math::{Se3, So3, Vec3};

fn ms(stamps: &[i64]) -> Vec<i64> {
    stamps.iter().map(|stamp| stamp * 1_000_000).collect()
}

const MAX_SPACING_NS: u64 = 20_000_000;

#[test]
fn keeps_only_pairs_inside_one_reference_island() {
    let reference = ms(&[0, 10, 20, 100, 110, 120]);
    let estimate = ms(&[0, 10, 20, 50, 100, 110]);
    let report = mask_by_truth(&reference, &estimate, MAX_SPACING_NS).unwrap();
    assert_eq!(report.pairs, [(0, 1), (1, 2), (4, 5)]);
    assert_eq!((report.covered_estimates, report.total_estimates), (5, 6));
}

#[test]
fn never_joins_neighboring_islands() {
    let reference = ms(&[0, 20, 100, 120]);
    let report = mask_by_truth(&reference, &ms(&[20, 100]), MAX_SPACING_NS).unwrap();
    assert!(report.pairs.is_empty());
    assert_eq!(report.covered_estimates, 2);
}

#[test]
fn empty_inputs_give_zero_pairs() {
    for (reference, estimate) in [(vec![], vec![]), (vec![], ms(&[0, 10]))] {
        let report = mask_by_truth(&reference, &estimate, MAX_SPACING_NS).unwrap();
        assert!(report.pairs.is_empty());
        assert_eq!(report.covered_estimates, 0);
        assert_eq!(report.total_estimates, estimate.len());
    }
    let report = mask_by_truth(&ms(&[0, 10]), &[], MAX_SPACING_NS).unwrap();
    assert!(report.pairs.is_empty());
}

#[test]
fn rejects_unsorted_stamps() {
    let sorted = ms(&[0, 10]);
    let unsorted = ms(&[10, 0]);
    for (reference, estimate) in [(&unsorted, &sorted), (&sorted, &unsorted)] {
        assert_eq!(
            mask_by_truth(reference, estimate, MAX_SPACING_NS),
            Err(TruthMaskError::NonMonotonicTimestamp)
        );
    }
}

fn track(stamps: &[i64]) -> Vec<TimedPose> {
    let pose = |timestamp_ns| TimedPose {
        timestamp_ns,
        pose: Se3 {
            rot: So3::exp(&Vec3::from_rows([[0.0]; 3])).unwrap(),
            trans: Vec3::from_rows([[0.0]; 3]),
        },
    };
    ms(stamps).into_iter().map(pose).collect()
}

#[test]
fn relative_pose_error_never_pairs_across_a_truth_hole() {
    let poses = track(&[0, 10, 20, 100, 110, 120]);
    let unmasked = relative_pose_error(&poses, &poses, 100_000_000).unwrap();
    assert_eq!(unmasked.translation_residuals.len(), 3);
    assert_eq!(
        relative_pose_error_within_islands(&poses, &poses, 100_000_000, MAX_SPACING_NS),
        Err(RpeError::EmptyPairs)
    );
    // The pairs starting at 20 and 120 ms have no partner 10 ms later,
    // so the two skipped starts do not include any cross-island pair.
    let report =
        relative_pose_error_within_islands(&poses, &poses, 10_000_000, MAX_SPACING_NS).unwrap();
    assert_eq!(report.translation_residuals.len(), 4);
    assert_eq!(report.skipped, 2);
}

#[test]
fn relative_pose_error_counts_a_cross_island_pair_as_skipped() {
    let poses = track(&[0, 10, 20, 30, 40, 70]);
    let report =
        relative_pose_error_within_islands(&poses, &poses, 30_000_000, MAX_SPACING_NS).unwrap();
    // Three starts have no partner and the 40 to 70 ms pair crosses the hole.
    assert_eq!(report.translation_residuals.len(), 2);
    assert_eq!(report.skipped, 4);
}

#[test]
fn relative_pose_error_splits_islands_on_the_full_reference() {
    let reference = track(&[0, 10, 20]);
    let estimate = track(&[0, 20]);
    let report =
        relative_pose_error_within_islands(&estimate, &reference, 20_000_000, 10_000_000).unwrap();
    assert_eq!(report.translation_residuals.len(), 1);
    assert_eq!(report.skipped, 1);
}
