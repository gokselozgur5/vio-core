#![forbid(unsafe_code)]

use vio_cli::{evaluate_tracks, Alignment, TimedPose};
use vio_math::{Se3, So3, Vec3};

const PATH: [[f64; 3]; 4] = [[0.0; 3], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0], [2.0, 2.0, 1.0]];

fn track(scale: f64) -> Vec<TimedPose> {
    PATH.iter()
        .zip(0_i64..)
        .map(|(point, index)| TimedPose {
            timestamp_ns: index,
            pose: Se3 {
                rot: So3::exp(&Vec3::from_rows([[0.1], [0.0], [0.2 * index as f64]])).unwrap(),
                trans: Vec3::from_rows(point.map(|value| [scale * value])),
            },
        })
        .collect()
}

#[test]
fn similarity_scale_is_applied_before_the_relative_error() {
    let record = evaluate_tracks("seq", &track(1.0), &track(2.0), Alignment::Sim3, 1).unwrap();
    assert!((record.scale - 2.0).abs() < 1e-12, "{}", record.scale);
    assert!(record.ate_rmse_m < 1e-9, "{}", record.ate_rmse_m);
    let rpe = record.rpe_translation_rmse_m;
    assert!(rpe < 1e-9, "{rpe}");
}

#[test]
fn a_rigidly_moved_reference_leaves_no_error_and_unit_scale() {
    let rigid = Se3 {
        rot: So3::exp(&Vec3::from_rows([[0.2], [-0.1], [0.3]])).unwrap(),
        trans: Vec3::from_rows([[1.5], [-0.7], [0.4]]),
    };
    let estimated = track(1.0);
    let mut reference = estimated.clone();
    for sample in &mut reference {
        sample.pose = rigid.compose(&sample.pose).unwrap();
    }
    let record = evaluate_tracks("seq", &estimated, &reference, Alignment::Se3, 1).unwrap();
    assert_eq!(record.scale, 1.0);
    assert_eq!(
        (record.matched, record.discarded, record.skipped),
        (4, 0, 1)
    );
    assert!(record.ate_rmse_m < 1e-9, "{}", record.ate_rmse_m);
    assert!(record.rpe_translation_rmse_m < 1e-9);
    assert!(record.rpe_rotation_rmse_rad < 1e-9);
}

#[test]
fn unmatched_samples_are_counted_and_left_out() {
    let estimated = track(1.0);
    let mut reference = estimated[1..].to_vec();
    let mut late = reference[2];
    late.timestamp_ns = 10;
    reference.push(late);
    let record = evaluate_tracks("seq", &estimated, &reference, Alignment::Se3, 1).unwrap();
    assert_eq!(
        (record.matched, record.discarded, record.skipped),
        (3, 2, 1)
    );
    assert!(record.ate_rmse_m < 1e-9, "{}", record.ate_rmse_m);
    assert!(record.rpe_translation_rmse_m < 1e-9);
    assert!(record.rpe_rotation_rmse_rad < 1e-9);
}
