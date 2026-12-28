#![forbid(unsafe_code)]

use vio_cli::{evaluate_tracks, Alignment, SequenceMetrics, TimedPose};
use vio_math::{Se3, So3, Vec3};

const PATH: [[f64; 3]; 4] = [[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]];
const SECOND_NS: i64 = 1_000_000_000;

fn track(scale: f64) -> Vec<TimedPose> {
    PATH.iter()
        .zip(0_i64..)
        .map(|(point, second)| TimedPose {
            timestamp_ns: second * SECOND_NS,
            pose: Se3 {
                rot: So3::exp(&Vec3::from_rows([[0.0]; 3])).unwrap(),
                trans: Vec3::from_rows(point.map(|value| [scale * value])),
            },
        })
        .collect()
}

fn evaluate(name: &str, scale: f64) -> SequenceMetrics {
    evaluate_tracks(name, &track(scale), &track(1.0), Alignment::Se3, SECOND_NS).unwrap()
}

#[test]
fn each_sequence_matches_its_reference_metrics() {
    for (name, scale, ate, translation) in [
        ("double", 2.0, 0.625_f64.sqrt(), 1.0),
        ("same", 1.0, 0.0, 0.0),
    ] {
        let record = evaluate(name, scale);
        for (value, expected) in [
            (record.ate_rmse_m, ate),
            (record.rpe_translation_rmse_m, translation),
            (record.rpe_rotation_rmse_rad, 0.0),
        ] {
            assert!((value - expected).abs() < 1e-12, "{name}: {record:?}");
        }
    }
}
