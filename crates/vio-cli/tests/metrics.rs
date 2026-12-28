#![forbid(unsafe_code)]

use std::io::{self, Write};
use vio_cli::{
    read_metrics_csv, write_metrics_csv, write_metrics_json, Alignment, MetricsError,
    SequenceMetrics,
};

fn sample() -> SequenceMetrics {
    SequenceMetrics {
        sequence: "MH_01".to_string(),
        matched: 3,
        discarded: 1,
        skipped: 2,
        alignment: Alignment::Se3,
        scale: 1.0,
        ate_rmse_m: 0.5,
        rpe_translation_rmse_m: 0.25,
        rpe_rotation_rmse_rad: 0.1,
        rpe_interval_ns: 1,
    }
}

#[test]
fn csv_and_json_share_counts_units_alignment_and_errors() {
    let records = [sample()];
    let mut csv = Vec::new();
    let mut json = Vec::new();
    write_metrics_csv(&mut csv, &records).unwrap();
    write_metrics_json(&mut json, &records).unwrap();
    let csv = String::from_utf8(csv).unwrap();
    let json = String::from_utf8(json).unwrap();
    let fields: Vec<_> = csv.lines().nth(1).unwrap().split(',').collect();
    let expected = [
        ("sequence", "MH_01"),
        ("matched", "3"),
        ("discarded", "1"),
        ("skipped", "2"),
        ("alignment", "se3"),
        ("scale", "1"),
        ("translation_unit", "m"),
        ("rotation_unit", "rad"),
        ("ate_rmse_m", "0.5"),
        ("rpe_translation_rmse_m", "0.25"),
        ("rpe_rotation_rmse_rad", "0.1"),
        ("rpe_interval_ns", "1"),
    ];
    for (index, (key, value)) in expected.into_iter().enumerate() {
        assert_eq!(fields[index], value, "{key}");
        let quoted = format!("\"{key}\":\"{value}\"");
        let bare = format!("\"{key}\":{value}");
        assert!(json.contains(&quoted) || json.contains(&bare), "{key}");
    }
}

struct FailWriter;

impl Write for FailWriter {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::other("write failed"))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn rejects_invalid_values_and_failed_writes() {
    let mut bad = sample();
    bad.ate_rmse_m = f64::NAN;
    let mut csv = Vec::new();
    assert!(matches!(
        write_metrics_csv(&mut csv, &[bad]),
        Err(MetricsError::InvalidValue)
    ));
    assert!(csv.is_empty());
    let records = [sample()];
    assert!(matches!(
        write_metrics_json(FailWriter, &records),
        Err(MetricsError::Io(_))
    ));
    let mut empty = sample();
    empty.sequence.clear();
    assert!(matches!(
        write_metrics_csv(&mut Vec::new(), &[empty]),
        Err(MetricsError::EmptySequence)
    ));
}

#[test]
fn every_document_ends_with_exactly_one_line_break() {
    let records = [sample()];
    let mut csv = Vec::new();
    let mut json = Vec::new();
    let mut empty = Vec::new();
    write_metrics_csv(&mut csv, &records).unwrap();
    write_metrics_json(&mut json, &records).unwrap();
    write_metrics_json(&mut empty, &[]).unwrap();
    assert!(csv.ends_with(b"\n") && !csv.ends_with(b"\n\n"));
    assert!(json.ends_with(b"]\n") && !json.ends_with(b"\n\n"));
    assert_eq!(empty, b"[]\n");
}

#[test]
fn rejects_a_negative_rpe_interval() {
    let mut record = sample();
    record.rpe_interval_ns = -1;
    assert!(matches!(
        vio_cli::validate_metrics(&record),
        Err(MetricsError::InvalidValue)
    ));
}

#[test]
fn csv_reads_back_and_refuses_another_unit() {
    let mut csv = Vec::new();
    write_metrics_csv(&mut csv, &[sample()]).unwrap();
    let csv = String::from_utf8(csv).unwrap();
    assert_eq!(read_metrics_csv(&csv).unwrap(), [sample()]);
    assert!(matches!(
        read_metrics_csv(&csv.replace(",m,", ",mm,")),
        Err(MetricsError::InvalidValue)
    ));
}

#[test]
fn csv_reads_back_a_quoted_name_and_refuses_a_broken_one() {
    let mut record = sample();
    record.sequence = "a,b\n\"c\"".to_string();
    let mut csv = Vec::new();
    write_metrics_csv(&mut csv, std::slice::from_ref(&record)).unwrap();
    let csv = String::from_utf8(csv).unwrap();
    assert_eq!(read_metrics_csv(&csv).unwrap(), [record]);
    for broken in [
        csv.trim_end().to_string(),
        csv.replace("\"\"\",", "\"\"\"x,"),
        csv.replace("\"\"\",", "\"\","),
        csv.replace(",1\n", ",1,\n"),
    ] {
        assert!(matches!(
            read_metrics_csv(&broken),
            Err(MetricsError::InvalidValue)
        ));
    }
}

#[test]
fn csv_refuses_a_bare_quote_or_carriage_return() {
    let mut csv = Vec::new();
    write_metrics_csv(&mut csv, &[sample()]).unwrap();
    let csv = String::from_utf8(csv).unwrap();
    for name in ["s\"t", "s\rt"] {
        let damaged = csv.replace("MH_01", name);
        assert!(matches!(
            read_metrics_csv(&damaged),
            Err(MetricsError::InvalidValue)
        ));
        let mut record = sample();
        record.sequence = name.to_string();
        let mut quoted = Vec::new();
        write_metrics_csv(&mut quoted, std::slice::from_ref(&record)).unwrap();
        let quoted = String::from_utf8(quoted).unwrap();
        assert_eq!(read_metrics_csv(&quoted).unwrap(), [record]);
    }
}
