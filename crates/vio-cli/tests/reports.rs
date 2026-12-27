#![forbid(unsafe_code)]

use vio_cli::{
    absolute_trajectory_error, parse_frame, parse_imu, relative_pose_error, replay,
    write_metrics_csv, write_metrics_json, Alignment, AteAlignment, SequenceMetrics, TimedPose,
};
use vio_math::{Se3, So3, Vec3};

const RECORDING: &str = "imu 0 0 0 0 0 0 9.81\nframe 0 1 1 0\nimu 500000000 0 0 0 0 0 9.81\nframe 500000000 1 1 1\nimu 1000000000 0.5 0 0 0 0 9.81\nframe 1000000000 1 1 2\nimu 1500000000 0 0 0 0 0 9.81\nframe 1500000000 1 1 3\nimu 2000000000 0 0 0 0 0 9.81\nframe 2000000000 1 1 4";

fn replay_once() -> Vec<TimedPose> {
    let mut imu = Vec::new();
    let mut records = Vec::new();
    for line in RECORDING.lines() {
        let (tag, payload) = line.split_once(' ').unwrap();
        match tag {
            "imu" => imu.push(parse_imu(payload).unwrap()),
            "frame" => records.push(parse_frame(payload).unwrap()),
            other => panic!("first failing input: {other}"),
        }
    }
    let frames: Vec<_> = records.iter().map(|r| r.as_frame().unwrap()).collect();
    replay(&imu, &frames).unwrap()
}

fn pose_words(sample: &TimedPose) -> Vec<u64> {
    let trans = sample.pose.trans.into_rows().into_iter().flatten();
    let rot = sample.pose.rot.matrix().into_rows().into_iter().flatten();
    core::iter::once(sample.timestamp_ns as u64)
        .chain(trans.chain(rot).map(f64::to_bits))
        .collect()
}

fn checksum(poses: &[TimedPose]) -> u64 {
    poses
        .iter()
        .flat_map(pose_words)
        .fold(0xcbf29ce484222325, |hash, word| {
            (hash ^ word).wrapping_mul(0x100000001b3)
        })
}

#[test]
fn repeated_replay_matches_canonical_pose_checksums() {
    let (first, second) = (replay_once(), replay_once());
    assert_eq!(first.len(), second.len());
    for (index, (left, right)) in first.iter().zip(&second).enumerate() {
        assert_eq!(
            pose_words(left),
            pose_words(right),
            "first failing input: {index}"
        );
    }
    assert_eq!(checksum(&first), checksum(&second));
    assert_eq!(evaluate(&first), evaluate(&second));
    assert_eq!(export(&evaluate(&first)), export(&evaluate(&second)));
}

fn export(record: &SequenceMetrics) -> (String, String) {
    let mut csv = Vec::new();
    let mut json = Vec::new();
    write_metrics_csv(&mut csv, std::slice::from_ref(record)).unwrap();
    write_metrics_json(&mut json, std::slice::from_ref(record)).unwrap();
    (
        String::from_utf8(csv).unwrap(),
        String::from_utf8(json).unwrap(),
    )
}

fn reference() -> Vec<TimedPose> {
    (0..5)
        .map(|index| TimedPose {
            timestamp_ns: index * 500_000_000,
            pose: Se3 {
                rot: So3::identity(),
                trans: Vec3::from_rows([[index as f64], [0.0], [0.0]]),
            },
        })
        .collect()
}

fn evaluate(estimated: &[TimedPose]) -> SequenceMetrics {
    let reference = reference();
    let ate = absolute_trajectory_error(estimated, &reference, AteAlignment::Unaligned).unwrap();
    let rpe = relative_pose_error(estimated, &reference, 500_000_000).unwrap();
    SequenceMetrics {
        sequence: "synthetic".to_string(),
        matched: ate.residuals.len(),
        discarded: ate.discarded,
        skipped: rpe.skipped,
        alignment: Alignment::Se3,
        scale: 1.0,
        ate_rmse_m: ate.rmse,
        rpe_translation_rmse_m: rpe.translation_rmse,
        rpe_rotation_rmse_rad: rpe.rotation_rmse,
        rpe_interval_ns: 500_000_000,
    }
}

fn csv_value(document: &str, key: &str) -> String {
    let mut lines = document.lines();
    let header: Vec<_> = lines.next().unwrap().split(',').collect();
    let row: Vec<_> = lines.next().unwrap().split(',').collect();
    let index = header.iter().position(|name| *name == key).unwrap();
    row[index].to_string()
}

fn json_value(document: &str, key: &str) -> String {
    let needle = format!("\"{key}\":");
    let rest = document.split_once(&needle).expect(key).1;
    match rest.strip_prefix('"') {
        Some(quoted) => quoted.split('"').next().unwrap().to_string(),
        None => rest.split([',', '}']).next().unwrap().to_string(),
    }
}

#[test]
fn csv_and_json_share_units_counts_and_alignment() {
    let record = evaluate(&replay_once());
    let (csv, json) = export(&record);
    for key in [
        "translation_unit",
        "rotation_unit",
        "matched",
        "discarded",
        "skipped",
        "alignment",
        "scale",
    ] {
        assert_eq!(
            csv_value(&csv, key),
            json_value(&json, key),
            "first failing input: {key}"
        );
    }
    assert_eq!(csv_value(&csv, "translation_unit"), "m");
    assert_eq!(csv_value(&csv, "rotation_unit"), "rad");
    assert_eq!(csv_value(&csv, "alignment"), "se3");
    assert_eq!(csv_value(&csv, "matched"), record.matched.to_string());
}
