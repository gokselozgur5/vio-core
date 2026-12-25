use vio_cli::{associate_stamps, StampPairError, TimedPose};
use vio_math::{Se3, So3, Vec3};

fn pose(timestamp_ns: i64) -> TimedPose {
    TimedPose {
        timestamp_ns,
        pose: Se3 {
            rot: So3::identity(),
            trans: Vec3::from_rows([[0.0]; 3]),
        },
    }
}

#[test]
fn matches_unequal_rates_and_prefers_the_earlier_estimate_on_a_tie() {
    let estimated = [pose(4), pose(8), pose(12), pose(16), pose(20)];
    let reference = [pose(10), pose(19)];

    let report = associate_stamps(&estimated, &reference, 2).unwrap();

    assert_eq!(report.pairs, vec![(0, 1), (1, 4)]);
    assert_eq!(report.unused_estimates, 3);
    assert_eq!(report.unmatched_references, 0);
}

#[test]
fn consumes_each_estimate_once_and_counts_both_sides() {
    let estimated = [pose(10), pose(30), pose(40)];
    let reference = [pose(10), pose(11), pose(28), pose(50)];

    let report = associate_stamps(&estimated, &reference, 1).unwrap();

    assert_eq!(report.pairs, vec![(0, 0)]);
    assert_eq!(report.unused_estimates, 2);
    assert_eq!(report.unmatched_references, 3);
}

#[test]
fn handles_empty_tracks_and_the_full_timestamp_range() {
    let estimated = [pose(i64::MIN)];
    let reference = [pose(i64::MAX)];

    let report = associate_stamps(&estimated, &reference, u64::MAX).unwrap();
    assert_eq!(report.pairs, vec![(0, 0)]);

    let report = associate_stamps(&estimated, &[], 0).unwrap();
    assert!(report.pairs.is_empty());
    assert_eq!(report.unused_estimates, 1);
    assert_eq!(report.unmatched_references, 0);
}

#[test]
fn rejects_descending_timestamps_and_consumes_duplicates_in_input_order() {
    let reference = [pose(2), pose(2), pose(2)];
    assert_eq!(
        associate_stamps(&[pose(2), pose(1)], &reference, 0),
        Err(StampPairError::NonMonotonicTimestamp)
    );
    assert_eq!(
        associate_stamps(&[], &[pose(2), pose(1)], 0),
        Err(StampPairError::NonMonotonicTimestamp)
    );

    let report = associate_stamps(&[pose(2), pose(2)], &reference, 0).unwrap();
    assert_eq!(report.pairs, vec![(0, 0), (1, 1)]);
    assert_eq!(report.unmatched_references, 1);
}
