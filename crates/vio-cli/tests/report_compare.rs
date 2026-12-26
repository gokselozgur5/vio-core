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

#[test]
fn rejects_a_sequence_repeated_inside_one_report() {
    let twice = [run("A", 1.0), run("A", 2.0)];
    let once = [run("A", 1.0)];
    let duplicate = |side| CompareError::DuplicateSequence {
        side,
        sequence: "A".to_string(),
    };
    let error = compare_reports(&twice, &once).unwrap_err();
    assert_eq!(error, duplicate(ReportSide::Baseline));
    let error = compare_reports(&once, &twice).unwrap_err();
    assert_eq!(error, duplicate(ReportSide::Candidate));
}

#[test]
fn lists_a_different_rpe_interval_as_not_comparable() {
    let baseline = [run("D", 1.0), run("E", 1.0)];
    let mut candidate = [run("D", 3.0), run("E", 2.0)];
    candidate[0].rpe_interval_ns = 200_000_000;
    let report = compare_reports(&baseline, &candidate).unwrap();
    assert_eq!(report.not_comparable, ["D"]);
    assert_eq!(report.changes.len(), 1);
    assert_eq!(report.changes[0].sequence, "E");
    assert!(report.only_in_baseline.is_empty());
    assert!(report.only_in_candidate.is_empty());
}

#[test]
fn lists_a_different_alignment_as_not_comparable() {
    let se3 = [run("D", 1.0)];
    let mut sim3 = [run("D", 3.0)];
    sim3[0].alignment = Alignment::Sim3;
    sim3[0].scale = 2.0;
    for (baseline, candidate) in [(&se3, &sim3), (&sim3, &se3)] {
        let report = compare_reports(baseline, candidate).unwrap();
        assert_eq!(report.not_comparable, ["D"]);
        assert!(report.changes.is_empty());
        assert!(report.only_in_baseline.is_empty());
        assert!(report.only_in_candidate.is_empty());
    }
}

#[test]
fn scale_does_not_decide_whether_runs_are_comparable() {
    let sim3 = |ate_rmse_m, scale| SequenceMetrics {
        alignment: Alignment::Sim3,
        scale,
        ..run("D", ate_rmse_m)
    };
    let report = compare_reports(&[sim3(1.0, 1.5)], &[sim3(3.0, 2.0)]).unwrap();
    assert!(report.not_comparable.is_empty());
    assert_eq!(report.changes.len(), 1);
    assert_eq!(report.changes[0].ate_rmse_m, 2.0);
    let report = compare_reports(&[run("D", 1.0)], &[sim3(3.0, 1.0)]).unwrap();
    assert_eq!(report.not_comparable, ["D"]);
    assert!(report.changes.is_empty());
}

#[test]
fn rejects_non_finite_values_even_in_unmatched_runs() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for field in 0..3 {
            let mut bad = run("Z", 1.0);
            *[
                &mut bad.ate_rmse_m,
                &mut bad.rpe_translation_rmse_m,
                &mut bad.rpe_rotation_rmse_rad,
            ][field] = value;
            let expected = |side| CompareError::NonFinite {
                side,
                sequence: "Z".to_string(),
            };
            let error = compare_reports(std::slice::from_ref(&bad), &[]).unwrap_err();
            assert_eq!(error, expected(ReportSide::Baseline));
            let error = compare_reports(&[], &[bad]).unwrap_err();
            assert_eq!(error, expected(ReportSide::Candidate));
        }
    }
}

#[test]
fn rejects_records_the_writer_would_refuse() {
    let edits: [fn(&mut SequenceMetrics); 4] = [
        |record| record.ate_rmse_m = -1.0,
        |record| record.rpe_interval_ns = 0,
        |record| record.matched = 0,
        |record| record.sequence.clear(),
    ];
    for edit in edits {
        let mut bad = run("A", 1.0);
        edit(&mut bad);
        let good = run("A", 1.0);
        let expected = |side| CompareError::InvalidRecord {
            side,
            sequence: bad.sequence.clone(),
        };
        let (bad_one, good_one) = (std::slice::from_ref(&bad), std::slice::from_ref(&good));
        let error = compare_reports(bad_one, good_one).unwrap_err();
        assert_eq!(error, expected(ReportSide::Baseline));
        let error = compare_reports(good_one, bad_one).unwrap_err();
        assert_eq!(error, expected(ReportSide::Candidate));
    }
}

#[test]
fn compare_errors_print_the_side_and_sequence() {
    let cases = [
        (
            CompareError::DuplicateSequence {
                side: ReportSide::Baseline,
                sequence: "A".to_string(),
            },
            "baseline report repeats sequence \"A\"",
        ),
        (
            CompareError::NonFinite {
                side: ReportSide::Candidate,
                sequence: "Z".to_string(),
            },
            "candidate report has a non-finite error value in sequence \"Z\"",
        ),
        (
            CompareError::InvalidRecord {
                side: ReportSide::Baseline,
                sequence: "A".to_string(),
            },
            "baseline report has an invalid record in sequence \"A\"",
        ),
    ];
    for (value, message) in cases {
        let error: Box<dyn std::error::Error> = Box::new(value);
        assert_eq!(error.to_string(), message);
    }
}
