use vio_loop::verify::{verify_loop, LoopGateConfig, LoopGateError};
use vio_math::{Matrix, Sim3, So3, Vec3, VioError};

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
        .map(f64::from)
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

#[test]
fn refuses_invalid_input_and_low_scores() {
    let source = cloud(1.0);
    let gate = |score, target: &[Vec3<f64>], config| {
        verify_loop(score, &source, target, &mut [0.0; 12], config)
    };
    let invalid = |e| Err(LoopGateError::InvalidInput(e));
    let weak = LoopGateConfig {
        min_inliers: 3,
        ..CONFIG
    };
    let mut broken = source.clone();
    broken[0] = vec3(f64::NAN, 0.0, 0.0);
    let low = gate(0.4, &source, CONFIG);
    assert_eq!(low, Err(LoopGateError::LowVisualScore));
    let bad = invalid(VioError::InvalidParameter);
    assert_eq!(gate(0.9, &source[1..], CONFIG), bad);
    assert_eq!(gate(0.9, &source, weak), bad);
    let nan = invalid(VioError::NonFiniteInput);
    assert_eq!(gate(0.9, &broken, CONFIG), nan);
    assert_eq!(gate(f64::NAN, &source, CONFIG), nan);
}

#[test]
fn rejects_matches_onto_one_target_patch() {
    let source = cloud(1.0);
    let target: Vec<_> = (0..12)
        .map(|i| {
            let [[x], [y], [z]] = source[(i * 5 + 3) % 12].into_rows();
            vec3(5.0 + 0.005 * x, 0.005 * y, 0.005 * z)
        })
        .collect();
    let got = verify_loop(1.0, &source, &target, &mut [0.0; 12], CONFIG);
    assert_eq!(got, Err(LoopGateError::Clustered));
}

#[test]
fn rejects_nearly_collinear_inliers() {
    let line = |k: f64| -> Vec<Vec3<f64>> {
        (0..12)
            .map(f64::from)
            .map(|i| {
                let (a, b) = (7.3 * i * k, 3.1 * i * k);
                vec3(i, 0.001 * a.sin(), 0.001 * b.cos())
            })
            .collect()
    };
    let got = verify_loop(1.0, &line(1.0), &line(2.0), &mut [0.0; 12], CONFIG);
    assert_eq!(got, Err(LoopGateError::InsufficientSupport));
}

#[test]
fn accepts_a_planar_cloud() {
    let source: Vec<_> = (0..12)
        .map(f64::from)
        .map(|i| vec3(i % 5.0, i % 3.0, 0.0))
        .collect();
    let target: Vec<_> = source.iter().map(|p| truth().act(p).unwrap()).collect();
    let fit = verify_loop(0.9, &source, &target, &mut [0.0; 12], CONFIG).unwrap();
    assert!((fit.scale - 1.5).abs() < 1e-9);
}

#[test]
fn accepts_a_cloud_past_the_line_limit() {
    let side = |i: u8, bit: u8| if i & bit == 0 { -3.5 } else { 3.5 };
    let corners: Vec<_> = (0..8)
        .map(|i| vec3(side(i, 1), side(i, 2), side(i, 4)))
        .collect();
    let config = LoopGateConfig {
        max_residual: 1.0,
        ..CONFIG
    };
    let fit = verify_loop(1.0, &corners, &corners, &mut [0.0; 8], config).unwrap();
    assert!((fit.scale - 1.0).abs() < 1e-9);
}

#[test]
fn accepts_a_run_of_outliers() {
    let source = cloud(1.0);
    let mut target: Vec<_> = source.iter().map(|p| truth().act(p).unwrap()).collect();
    for (i, far) in (0..4).map(f64::from).zip(&mut target) {
        *far = vec3(50.0 + i * i, -3.0 * i, 20.0);
    }
    let fit = verify_loop(0.9, &source, &target, &mut [0.0; 12], CONFIG).unwrap();
    assert!((fit.scale - 1.5).abs() < 1e-9);
}

#[test]
fn accepts_a_planar_grid() {
    let grid = |y: fn(u8) -> u8| -> Vec<_> {
        (0..12)
            .map(|i| vec3(f64::from(i % 4), f64::from(y(i)), 0.0))
            .collect()
    };
    for points in [grid(|i| i % 3), grid(|i| i / 4)] {
        let fit = verify_loop(0.9, &points, &points, &mut [0.0; 12], CONFIG).unwrap();
        assert!((fit.scale - 1.0).abs() < 1e-9);
    }
}
