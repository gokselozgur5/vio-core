#![forbid(unsafe_code)]

use vio_cli::{write_metrics_csv, write_metrics_json, Alignment, SequenceMetrics};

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
    let row = csv.lines().nth(1).unwrap();
    for token in [
        "MH_01", "3", "1", "2", "se3", "1", "m", "rad", "0.5", "0.25", "0.1",
    ] {
        assert!(row.split(',').any(|field| field == token), "{token}");
        assert!(json.contains(token), "{token}");
    }
    assert!(csv.contains("translation_unit,rotation_unit,ate_rmse_m"));
    assert!(json.contains("\"translation_unit\":\"m\""));
    assert!(json.contains("\"rotation_unit\":\"rad\""));
    assert!(json.contains("\"alignment\":\"se3\""));
}
