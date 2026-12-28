#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use vio_cli::{
    compare_reports, evaluate_tracks, Alignment, AteError, EvaluateError, SequenceMetrics,
    TimedPose,
};
use vio_math::{Se3, So3, Vec3};

const PATH: [[f64; 3]; 4] = [[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]];
const SECOND_NS: i64 = 1_000_000_000;

/// Name, position scale and stamp shift of each estimate against the reference.
const FIXTURES: [(&str, f64, i64); 3] = [
    ("double", 2.0, 0),
    ("same", 1.0, 0),
    ("disjoint", 1.0, SECOND_NS / 2),
];

fn track(scale: f64, shift_ns: i64) -> Vec<TimedPose> {
    PATH.iter()
        .zip(0_i64..)
        .map(|(point, second)| TimedPose {
            timestamp_ns: second * SECOND_NS + shift_ns,
            pose: Se3 {
                rot: So3::exp(&Vec3::from_rows([[0.0]; 3])).unwrap(),
                trans: Vec3::from_rows(point.map(|value| [scale * value])),
            },
        })
        .collect()
}

fn evaluate(name: &str, scale: f64, shift_ns: i64) -> Result<SequenceMetrics, EvaluateError> {
    let estimated = track(scale, shift_ns);
    let reference = track(1.0, 0);
    evaluate_tracks(name, &estimated, &reference, Alignment::Se3, SECOND_NS)
}

/// Evaluates the fixtures in the given order; a failed one leaves no record.
fn batch(order: &[(&str, f64, i64)]) -> BTreeMap<String, SequenceMetrics> {
    let mut records = BTreeMap::new();
    for &(name, scale, shift_ns) in order {
        match evaluate(name, scale, shift_ns) {
            Ok(record) => assert!(records.insert(name.to_string(), record).is_none()),
            Err(error) => assert!(
                name == "disjoint" && matches!(error, EvaluateError::Ate(AteError::EmptyMatch)),
                "{name}: {error:?}"
            ),
        }
    }
    records
}

#[test]
fn each_sequence_matches_its_reference_metrics() {
    for (name, scale, ate, translation) in [
        ("double", 2.0, 0.625_f64.sqrt(), 1.0),
        ("same", 1.0, 0.0, 0.0),
    ] {
        let record = evaluate(name, scale, 0).unwrap();
        for (value, expected) in [
            (record.ate_rmse_m, ate),
            (record.rpe_translation_rmse_m, translation),
            (record.rpe_rotation_rmse_rad, 0.0),
        ] {
            assert!((value - expected).abs() < 1e-12, "{name}: {record:?}");
        }
    }
}

#[test]
fn order_does_not_matter_and_a_failed_sequence_has_no_record() {
    let mut reversed = FIXTURES;
    reversed.reverse();
    let records = batch(&FIXTURES);
    assert_eq!(records, batch(&reversed));
    assert_eq!(records.keys().collect::<Vec<_>>(), ["double", "same"]);
}

#[test]
fn a_missing_sequence_is_reported_as_missing_not_as_zero_error() {
    let candidate: Vec<_> = batch(&FIXTURES).into_values().collect();
    let mut baseline = candidate.clone();
    let mut disjoint = evaluate("disjoint", 1.0, 0).unwrap();
    disjoint.ate_rmse_m = 0.5;
    baseline.push(disjoint);
    let report = compare_reports(&baseline, &candidate).unwrap();
    assert_eq!(report.only_in_baseline, ["disjoint"]);
    let compared: Vec<_> = report.changes.iter().map(|c| &c.sequence).collect();
    assert_eq!(compared, ["double", "same"]);
}
