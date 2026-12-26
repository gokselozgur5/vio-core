#![forbid(unsafe_code)]

use vio_cli::{compare_reports, Alignment, CompareError, ReportSide, SequenceMetrics};

fn run(sequence: &str, ate_rmse_m: f64) -> SequenceMetrics {
    SequenceMetrics {
        sequence: sequence.to_string(),
        matched: 3,
        discarded: 0,
        skipped: 0,
        alignment: Alignment::Se3,
        scale: 1.0,
        ate_rmse_m,
        rpe_translation_rmse_m: 0.5,
        rpe_rotation_rmse_rad: 0.25,
        rpe_interval_ns: 100_000_000,
    }
}

#[test]
fn joins_shuffled_reports_by_sequence_with_signed_changes() {
    let baseline = [run("A", 1.0), run("B", 2.0)];
    let mut candidate = [run("B", 1.5), run("A", 1.25), run("C", 9.0)];
    candidate[1].rpe_translation_rmse_m = 0.25;
    candidate[1].rpe_rotation_rmse_rad = 0.75;
    let report = compare_reports(&baseline, &candidate).unwrap();
    let changes: Vec<_> = report
        .changes
        .iter()
        .map(|c| (c.sequence.as_str(), c.ate_rmse_m, c.rpe_translation_rmse_m))
        .collect();
    assert_eq!(changes, [("A", 0.25, -0.25), ("B", -0.5, 0.0)]);
    assert_eq!(report.changes[0].rpe_rotation_rmse_rad, 0.5);
    assert_eq!(report.only_in_candidate, ["C"]);
    assert!(report.only_in_baseline.is_empty());
}
