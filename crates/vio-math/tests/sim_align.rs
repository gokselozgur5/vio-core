use vio_math::{estimate_similarity, Sim3, Vec3, VioError};

const SOURCE: [[f64; 3]; 4] = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
/// `2 * Rz(90 deg) * p + (1, 2, 3)` for each source point.
const TARGET: [[f64; 3]; 4] = [[1., 2., 3.], [1., 4., 3.], [-1., 2., 3.], [1., 2., 5.]];
const RZ: [[f64; 3]; 3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]];

fn points(values: &[[f64; 3]]) -> Vec<Vec3<f64>> {
    values
        .iter()
        .map(|p| Vec3::from_rows(p.map(|v| [v])))
        .collect()
}

fn fit(source: &[[f64; 3]], target: &[[f64; 3]], w: &[f64]) -> Result<Sim3<f64>, VioError> {
    estimate_similarity(&points(source), &points(target), w)
}

fn assert_near(sim: Sim3<f64>, tolerance: f64) {
    assert!((sim.scale - 2.0).abs() < tolerance, "scale {}", sim.scale);
    let rot = sim.rot.matrix().into_rows();
    for (a, b) in rot.iter().flatten().zip(RZ.iter().flatten()) {
        assert!((a - b).abs() < tolerance, "rotation {rot:?}");
    }
    for ([a], b) in sim.trans.into_rows().into_iter().zip([1., 2., 3.]) {
        assert!((a - b).abs() < tolerance, "translation {a} != {b}");
    }
}

#[test]
fn negligible_weight_does_not_drag_the_fit() {
    let mut source = SOURCE.to_vec();
    let mut target = TARGET.to_vec();
    source.push([2., 2., 2.]);
    target.push([50., -50., 50.]);
    let sim = fit(&source, &target, &[1., 1., 1., 1., 1e-12]).unwrap();
    assert_near(sim, 1e-9);
}

#[test]
fn noisy_correspondences_recover_the_scale() {
    let mut target = TARGET;
    for (i, p) in target.iter_mut().enumerate() {
        for (j, v) in p.iter_mut().enumerate() {
            *v += if (i + j) % 2 == 0 { 0.004 } else { -0.003 };
        }
    }
    assert_near(fit(&SOURCE, &target, &[1.0; 4]).unwrap(), 0.02);
}

#[test]
fn collinear_points_are_singular() {
    let line = [[0., 0., 0.], [0.3, 0.1, 0.7], [0.9, 0.3, 2.1]];
    for (source, target) in [(&line[..], &TARGET[..3]), (&SOURCE[..3], &line[..])] {
        let result = fit(source, target, &[1.0; 3]);
        assert_eq!(result, Err(VioError::SingularMatrix));
    }
}

#[test]
fn unusable_weights_are_rejected() {
    for weights in [[0.0; 4], [1.0, 1.0, 1.0, -1.0]] {
        let result = fit(&SOURCE, &TARGET, &weights);
        assert_eq!(result, Err(VioError::InvalidParameter));
    }
}

#[test]
fn mirrored_target_never_returns_a_reflection() {
    let source = [[0., 0., 0.], [3., 0., 0.], [0., 2., 0.], [0., 0., 1.]];
    let mirrored = source.map(|[x, y, z]| [-x, y, z]);
    let rot = fit(&source, &mirrored, &[1.0; 4]).unwrap().rot;
    let [a, b, c] = rot.matrix().into_rows();
    let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0]);
    assert!((det - 1.0).abs() < 1e-12, "determinant {det}");
}

#[test]
fn nearly_collinear_cloud_far_from_the_origin_is_singular() {
    for (offset, dir) in [(1000.0, [0.01, 0.02, 0.04]), (10000.0, [0.1, 0.1, 0.5])] {
        let line = [0.0, 1.0, 3.0].map(|t| dir.map(|d| offset + t * d));
        for (source, target) in [(&line[..], &SOURCE[..3]), (&SOURCE[..3], &line[..])] {
            let result = fit(source, target, &[1.0; 3]);
            assert_eq!(result, Err(VioError::SingularMatrix), "offset {offset}");
        }
    }
}

#[test]
fn well_conditioned_clouds_far_from_the_origin_still_fit() {
    let far = SOURCE.map(|p| p.map(|v| v + 1000.0));
    let sim = fit(&far, &TARGET, &[1.0; 4]).unwrap();
    assert!((sim.scale - 2.0).abs() < 1e-9, "scale {}", sim.scale);
    let shifted = TARGET.map(|p| p.map(|v| v + 1000.0));
    let sim = fit(&SOURCE, &shifted, &[1.0; 4]).unwrap();
    assert_near_shifted(sim, 1000.0);
}

fn assert_near_shifted(mut sim: Sim3<f64>, shift: f64) {
    let trans = sim.trans.into_rows().map(|[v]| [v - shift]);
    sim.trans = Vec3::from_rows(trans);
    assert_near(sim, 1e-9);
}

fn fit_f32(source: &[[f32; 3]], target: &[[f32; 3]]) -> Result<Sim3<f32>, VioError> {
    let points = |v: &[[f32; 3]]| -> Vec<Vec3<f32>> {
        v.iter().map(|p| Vec3::from_rows(p.map(|v| [v]))).collect()
    };
    estimate_similarity(&points(source), &points(target), &vec![1.0; source.len()])
}

/// `SOURCE` and `TARGET` in `f32` with `offset` added to every coordinate.
fn fit_shifted_f32(offset: f32) -> Result<Sim3<f32>, VioError> {
    let shift = |v: [[f64; 3]; 4]| v.map(|p| p.map(|v| v as f32 + offset));
    fit_f32(&shift(SOURCE), &shift(TARGET))
}

fn assert_scale_and_rotation_f32(sim: Sim3<f32>) {
    assert!((sim.scale - 2.0).abs() < 1e-5, "scale {}", sim.scale);
    let rot = sim.rot.matrix().into_rows();
    for (a, b) in rot.iter().flatten().zip(RZ.iter().flatten()) {
        assert!((a - *b as f32).abs() < 1e-5, "rotation {rot:?}");
    }
}

#[test]
fn single_precision_cloud_far_from_the_origin_still_fits() {
    assert_scale_and_rotation_f32(fit_shifted_f32(1e6).unwrap());
}

#[test]
fn single_precision_offsets_on_both_sides_of_the_supported_range() {
    assert_scale_and_rotation_f32(fit_shifted_f32(1e5).unwrap());
    assert_eq!(fit_shifted_f32(1e7).err(), Some(VioError::SingularMatrix));
}

#[test]
fn single_precision_line_far_from_the_origin_is_singular() {
    let source = SOURCE.map(|p| p.map(|v| v as f32));
    for offset in [1e3_f32, 1e5, 1e6] {
        let line = [0.0, 1.0, 3.0].map(|t| [0.3, 0.1, 0.7].map(|d| offset + t * d));
        for (from, to) in [(&line[..], &source[..3]), (&source[..3], &line[..])] {
            let result = fit_f32(from, to).err();
            assert_eq!(result, Some(VioError::SingularMatrix), "offset {offset}");
        }
    }
}

#[test]
fn single_precision_line_with_many_points_is_singular() {
    let line = |offset: f32, count: u16, scale: f32| -> Vec<[f32; 3]> {
        (0..count)
            .map(|k| [0.11, 0.07, 0.03].map(|d| offset + scale * f32::from(k) * d))
            .collect()
    };
    for count in [128, 1000, 10000] {
        for offset in [1e3_f32, 1e5, 1e6] {
            let result = fit_f32(&line(offset, count, 1.0), &line(offset, count, 2.0)).err();
            let case = format!("{count} points at offset {offset}");
            assert_eq!(result, Some(VioError::SingularMatrix), "{case}");
        }
    }
}

/// Point `k` of `n` is `offset + extent * (k / n) * d` per axis.
fn long_line_f32(n: u32, offset: f32, extent: f32) -> Vec<[f32; 3]> {
    (0..n)
        .map(|k| [0.62, -0.31, 0.47].map(|d| offset + extent * (k as f32 / n as f32) * d))
        .collect()
}

#[test]
fn single_precision_line_with_very_large_point_counts_is_singular() {
    for (n, offset, extent) in [(1_000_000, 0.0, 1.0), (300_000, 1e3, 0.1)] {
        let line = long_line_f32(n, offset, extent);
        let result = fit_f32(&line, &line).err();
        assert_eq!(result, Some(VioError::SingularMatrix), "{n} points");
    }
}

#[test]
fn single_precision_cloud_with_a_million_points_still_fits() {
    let source: Vec<[f32; 3]> = (0..1_000_000_u32)
        .map(|k| [101, 103, 107].map(|m| (k % m) as f32 / m as f32))
        .collect();
    let target: Vec<[f32; 3]> = source
        .iter()
        .map(|&[x, y, z]| [1.0 - 2.0 * y, 2.0 + 2.0 * x, 3.0 + 2.0 * z])
        .collect();
    assert_scale_and_rotation_f32(fit_f32(&source, &target).unwrap());
}

#[test]
fn overflowing_cross_covariance_is_reported_as_non_finite() {
    let cloud = |scale: f32| SOURCE.map(|p| p.map(|v| v as f32 * scale));
    let result = fit_f32(&cloud(1e10), &cloud(1e30)).err();
    assert_eq!(result, Some(VioError::NonFiniteInput));
}

#[test]
fn single_precision_line_with_unequal_weights_is_singular() {
    let line: Vec<Vec3<f32>> = long_line_f32(1_000_000, 1e3, 1.0)
        .into_iter()
        .map(|p| Vec3::from_rows(p.map(|v| [v])))
        .collect();
    let mut weights = vec![0.1_f32; line.len()];
    weights[0] = 1.0;
    let result = estimate_similarity(&line, &line, &weights).err();
    assert_eq!(result, Some(VioError::SingularMatrix));
}
