use vio_loop::verify::{verify_loop, LoopGateConfig, LoopGateError};
use vio_math::{Matrix, Sim3, So3, Vec3};

const CONFIG: LoopGateConfig = LoopGateConfig {
    min_visual_score: 0.5,
    max_residual: 0.05,
    min_inliers: 6,
    min_spread: 1.0,
};

fn vec3(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Matrix::from_rows([[x], [y], [z]])
}

fn truth() -> Sim3<f64> {
    Sim3 {
        scale: 1.5,
        rot: So3::exp(&vec3(0.2, -0.1, 0.4)).unwrap(),
        trans: vec3(1.0, -2.0, 0.5),
    }
}

/// Twelve non-coplanar points scaled by `size`.
fn cloud(size: f64) -> Vec<Vec3<f64>> {
    (0..12)
        .map(|i| f64::from(i))
        .map(|i| vec3(size * (i % 4.0), size * (i % 3.0), size * (i * i % 7.0)))
        .collect()
}

#[test]
fn accepts_known_similarity_and_marks_outliers() {
    let source = cloud(1.0);
    let mut target: Vec<_> = source.iter().map(|p| truth().act(p).unwrap()).collect();
    target[2] = vec3(9.0, 9.0, 9.0);
    target[7] = vec3(-8.0, 3.0, 1.0);
    let mut weights = [0.5; 12];
    let fit = verify_loop(0.9, &source, &target, &mut weights, CONFIG).unwrap();
    for (i, weight) in weights.iter().enumerate() {
        assert_eq!(*weight, if i == 2 || i == 7 { 0.0 } else { 1.0 });
    }
    assert!((fit.scale - 1.5).abs() < 1e-9);
    for p in &source {
        let got = fit.act(p).unwrap().into_rows();
        let want = truth().act(p).unwrap().into_rows();
        assert!((0..3).all(|k| (got[k][0] - want[k][0]).abs() < 1e-9));
    }
}

#[test]
fn rejects_inconsistent_geometry_despite_high_score() {
    let source = cloud(1.0);
    let target: Vec<_> = (0..12).map(|i| source[(i * 5 + 3) % 12]).collect();
    let got = verify_loop(1.0, &source, &target, &mut [0.0; 12], CONFIG);
    assert_eq!(got, Err(LoopGateError::InsufficientSupport));
}

#[test]
fn rejects_a_tight_cluster() {
    let source = cloud(0.01);
    let got = verify_loop(0.9, &source, &source, &mut [0.0; 12], CONFIG);
    assert_eq!(got, Err(LoopGateError::Clustered));
}
