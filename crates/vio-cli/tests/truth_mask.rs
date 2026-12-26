use vio_cli::{mask_by_truth, TruthMaskError};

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
