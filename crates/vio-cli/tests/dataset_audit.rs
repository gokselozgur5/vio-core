use std::num::NonZeroU64;
use vio_cli::{audit_streams, require_clean_streams, DatasetAuditError};

fn ms(stamps: &[i64]) -> Vec<i64> {
    stamps.iter().map(|stamp| stamp * 1_000_000).collect()
}

const PERIOD_NS: i64 = 100_000_000;
const NO_LIMIT: NonZeroU64 = NonZeroU64::MAX;

#[test]
fn counts_and_locates_each_anomaly_and_blocks_the_solve() {
    let (images, inertial) = (ms(&[0, 100, 300]), ms(&[0, 10, 10, 50]));
    let report = audit_streams(&images, &inertial, PERIOD_NS, NO_LIMIT).unwrap();
    assert_eq!(
        (report.missing_images, report.first_missing_row),
        (1, Some(2))
    );
    assert_eq!(report.duplicate_times, 1);
    assert_eq!(report.first_image_duplicate_row, None);
    assert_eq!(report.first_inertial_duplicate_row, Some(2));
    assert_eq!(report.largest_inertial_gap_ns, 40_000_000);
    assert_eq!(report.largest_inertial_gap_row, Some(3));
    assert_eq!(report.overlap_ns, 50_000_000);
    assert_eq!(report.images_outside_inertial, 2);
    assert_eq!(report.first_uncovered_image_row, Some(1));
    assert!(report
        .to_string()
        .contains("images outside inertial span: 2 (first at image row 1)"));
    assert!(report
        .to_string()
        .contains("missing images: 1 (first at image row 2)"));
    assert_eq!(
        require_clean_streams(&images, &inertial, PERIOD_NS, NO_LIMIT),
        Err(DatasetAuditError::Anomalies(Box::new(report)))
    );
}

#[test]
fn clean_streams_pass_the_gate() {
    let inertial: Vec<i64> = (0..=20).map(|step| step * 10_000_000).collect();
    let report =
        require_clean_streams(&ms(&[0, 100, 200]), &inertial, PERIOD_NS, NO_LIMIT).unwrap();
    assert_eq!((report.missing_images, report.duplicate_times), (0, 0));
    assert_eq!(report.overlap_ns, 200_000_000);
}

#[test]
fn unordered_rows_are_reported_without_false_missing_images() {
    let report = audit_streams(&ms(&[0, 200, 100]), &ms(&[0, 200]), PERIOD_NS, NO_LIMIT).unwrap();
    assert_eq!(report.first_image_unordered_row, Some(2));
    assert_eq!(report.first_inertial_unordered_row, None);
    assert_eq!(report.missing_images, 0);
    assert!(!report.is_clean());
}

#[test]
fn streams_without_common_time_are_not_clean() {
    let report = audit_streams(&ms(&[0, 100]), &ms(&[200, 300]), PERIOD_NS, NO_LIMIT).unwrap();
    assert_eq!(report.overlap_ns, 0);
    assert!(!report.is_clean());
}

#[test]
fn empty_stream_and_nonpositive_period_are_errors() {
    let some = ms(&[0, 100]);
    for (images, inertial) in [(&[][..], &some[..]), (&some[..], &[][..])] {
        assert_eq!(
            require_clean_streams(images, inertial, PERIOD_NS, NO_LIMIT),
            Err(DatasetAuditError::EmptyStream)
        );
    }
    for period in [0, -1] {
        assert_eq!(
            audit_streams(&some, &some, period, NO_LIMIT),
            Err(DatasetAuditError::NonPositivePeriod)
        );
    }
}

#[test]
fn an_image_inside_the_inertial_span_is_covered_without_overlap() {
    for inertial in [&[0, 50, 100][..], &[50, 60][..]] {
        let report = require_clean_streams(&[50], inertial, 100, NO_LIMIT).unwrap();
        assert_eq!(report.images_outside_inertial, 0);
        assert_eq!(report.first_uncovered_image_row, None);
    }
}

#[test]
fn images_before_the_inertial_span_are_not_clean_despite_overlap() {
    let result = require_clean_streams(&[0, 100, 200], &[150, 160, 200], 100, NO_LIMIT);
    let Err(DatasetAuditError::Anomalies(report)) = result else {
        panic!("expected anomalies, got {result:?}");
    };
    assert_eq!(report.images_outside_inertial, 2);
    assert_eq!(report.first_uncovered_image_row, Some(0));
}

#[test]
fn uncovered_rows_follow_input_order_and_span_ends_are_covered() {
    let report = audit_streams(&[100, 200, 0], &[100, 200], 100, NO_LIMIT).unwrap();
    assert_eq!(report.images_outside_inertial, 1);
    assert_eq!(report.first_uncovered_image_row, Some(2));
}

#[test]
fn one_inertial_row_is_refused_before_the_solve() {
    assert_eq!(
        require_clean_streams(&[50], &[50], 100, NO_LIMIT),
        Err(DatasetAuditError::TooFewInertialRows)
    );
}

/// Images over five seconds, inertial rows every 10 ms with none strictly
/// between 1 s and 4 s.
fn inertial_dropout() -> (Vec<i64>, Vec<i64>) {
    let images = (0..=50).map(|step| step * PERIOD_NS).collect();
    let steps = (0..=100).chain(400..=500);
    (images, steps.map(|step| step * 10_000_000).collect())
}

#[test]
fn an_inertial_gap_above_the_limit_blocks_the_solve() {
    let (images, inertial) = inertial_dropout();
    let limit = NonZeroU64::new(20_000_000).unwrap();
    let result = require_clean_streams(&images, &inertial, PERIOD_NS, limit);
    let Err(DatasetAuditError::Anomalies(report)) = result else {
        panic!("expected anomalies, got {result:?}");
    };
    assert_eq!(report.first_excessive_inertial_gap_row, Some(101));
    assert_eq!(report.largest_inertial_gap_ns, 3_000_000_000);
    assert!(report
        .to_string()
        .contains("inertial gap over limit: (first at inertial row 101)"));
}

#[test]
fn an_inertial_gap_equal_to_the_limit_passes() {
    let (images, inertial) = inertial_dropout();
    let limit = NonZeroU64::new(3_000_000_000).unwrap();
    let report = require_clean_streams(&images, &inertial, PERIOD_NS, limit).unwrap();
    assert_eq!(report.first_excessive_inertial_gap_row, None);
}

#[test]
fn the_earliest_excessive_gap_is_named_even_when_a_later_one_is_larger() {
    let limit = NonZeroU64::new(20).unwrap();
    let report = audit_streams(&[0], &[0, 10, 40, 100], 100, limit).unwrap();
    assert_eq!(report.first_excessive_inertial_gap_row, Some(2));
    assert_eq!(report.largest_inertial_gap_row, Some(3));
}

fn replay_process(input: &str, extra: &[&str]) -> std::process::Output {
    use std::{io::Write, process::Stdio};
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_vio-cli"))
        .arg("replay")
        .args(extra)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let stdin = child.stdin.take().unwrap().write_all(input.as_bytes());
    stdin.unwrap();
    child.wait_with_output().unwrap()
}

const AUDITED: [&str; 2] = ["--image-period-ns", "100000000"];
const HOLE: &str = "\
imu 0 0 0 0 0 0 9.81
imu 300000000 0 0 0 0 0 9.81
frame 0 1 1 0
frame 100000000 1 1 0
frame 300000000 1 1 0";

#[test]
fn replay_with_a_period_refuses_a_missing_image_before_any_pose() {
    let output = replay_process(HOLE, &AUDITED);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("missing images: 1"), "{stderr}");
    assert!(stderr.contains("first finding at input line 5"), "{stderr}");
    assert!(replay_process(HOLE, &[]).status.success());
}

#[test]
fn replay_with_a_period_leaves_clean_output_unchanged() {
    let full = HOLE.replace("frame 300", "frame 200000000 1 1 0\nframe 300");
    let (audited, plain) = (replay_process(&full, &AUDITED), replay_process(&full, &[]));
    assert!(audited.status.success(), "{:?}", audited.stderr);
    assert!(plain.status.success());
    assert_eq!(audited.stdout, plain.stdout);
}
