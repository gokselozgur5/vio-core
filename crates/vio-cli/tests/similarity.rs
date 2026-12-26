#![forbid(unsafe_code)]

use vio_cli::{
    align_rigid, align_similarity, write_metrics_csv, write_metrics_json, AlignError, Alignment,
    MetricsError, SequenceMetrics, TimedPose,
};
use vio_math::{Se3, So3, Vec3};

const PLANAR: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

fn pose(xyz: [f64; 3]) -> TimedPose {
    TimedPose {
        timestamp_ns: 0,
        pose: Se3 {
            rot: So3::identity(),
            trans: Vec3::from_rows(xyz.map(|value| [value])),
        },
    }
}

fn distance(a: Vec3<f64>, b: Vec3<f64>) -> f64 {
    let pairs = a.into_rows().into_iter().zip(b.into_rows());
    pairs.map(|([x], [y])| (x - y).powi(2)).sum::<f64>().sqrt()
}

#[test]
fn recovers_planted_scale_that_a_rigid_fit_cannot() {
    let source = PLANAR.map(pose);
    let target = PLANAR.map(|point| pose(point.map(|value| 2.0 * value)));
    let similar = align_similarity(&source, &target).unwrap();
    let rigid = align_rigid(&source, &target).unwrap();
    assert!((similar.scale - 2.0).abs() < 1e-12, "{}", similar.scale);
    let mut rigid_residual = 0.0;
    for (from, to) in source.iter().zip(&target) {
        let mapped = similar.act(&from.pose.trans).unwrap();
        assert!(distance(mapped, to.pose.trans) < 1e-12);
        rigid_residual += distance(rigid.act(&from.pose.trans).unwrap(), to.pose.trans);
    }
    assert!(rigid_residual > 0.1, "{rigid_residual}");
}

fn assert_both_reject(source: &[[f64; 3]], target: &[[f64; 3]], expected: AlignError) {
    let source: Vec<_> = source.iter().copied().map(pose).collect();
    let target: Vec<_> = target.iter().copied().map(pose).collect();
    assert_eq!(align_similarity(&source, &target), Err(expected));
    assert_eq!(align_rigid(&source, &target), Err(expected));
}

#[test]
fn rejects_degenerate_input_like_the_rigid_fit() {
    let line = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]];
    assert_both_reject(&line, &line, AlignError::Unobservable);
    assert_both_reject(&[[1.0; 3]; 3], &PLANAR, AlignError::Unobservable);
    assert_both_reject(&PLANAR, &PLANAR[..2], AlignError::LengthMismatch);
    assert_both_reject(&PLANAR[..2], &PLANAR[..2], AlignError::TooFewPoses);
    let mut broken = PLANAR;
    broken[1][2] = f64::NAN;
    assert_both_reject(&broken, &PLANAR, AlignError::NonFiniteInput);
    assert_both_reject(&PLANAR, &broken, AlignError::NonFiniteInput);
}

#[test]
fn rejects_collinear_tracks_with_rounded_coordinates() {
    for n in [3, 4, 5, 10] {
        let line: Vec<_> = (0..n)
            .map(|i| [0.1, 0.2, 0.3].map(|step| f64::from(i) * step))
            .collect();
        assert_both_reject(&line, &line, AlignError::Unobservable);
    }
}

fn record(alignment: Alignment, scale: f64) -> SequenceMetrics {
    SequenceMetrics {
        sequence: "planar".to_string(),
        matched: 3,
        discarded: 0,
        skipped: 0,
        alignment,
        scale,
        ate_rmse_m: 0.0,
        rpe_translation_rmse_m: 0.0,
        rpe_rotation_rmse_rad: 0.0,
        rpe_interval_ns: 1,
    }
}

#[test]
fn both_writers_label_the_chosen_alignment() {
    for (alignment, scale, label) in [(Alignment::Sim3, 2.0, "sim3"), (Alignment::Se3, 1.0, "se3")]
    {
        let records = [record(alignment, scale)];
        let (mut csv, mut json) = (Vec::new(), Vec::new());
        write_metrics_csv(&mut csv, &records).unwrap();
        write_metrics_json(&mut json, &records).unwrap();
        let csv = String::from_utf8(csv).unwrap();
        let json = String::from_utf8(json).unwrap();
        assert!(
            csv.contains(&format!(",0,0,{label},{scale},m,rad,")),
            "{csv}"
        );
        let fields = format!("\"alignment\":\"{label}\",\"scale\":{scale},");
        assert!(json.contains(&fields), "{json}");
    }
}

#[test]
fn both_writers_reject_a_scale_the_alignment_cannot_produce() {
    let cases = [0.0, -2.0, f64::NAN, f64::INFINITY]
        .map(|scale| (Alignment::Sim3, scale))
        .into_iter()
        .chain([(Alignment::Se3, 2.0)]);
    for (alignment, scale) in cases {
        let records = [record(alignment, scale)];
        let csv = write_metrics_csv(Vec::new(), &records);
        let json = write_metrics_json(Vec::new(), &records);
        assert!(matches!(csv, Err(MetricsError::InvalidValue)), "{scale}");
        assert!(matches!(json, Err(MetricsError::InvalidValue)), "{scale}");
    }
}
