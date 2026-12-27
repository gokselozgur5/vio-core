use vio_frontend::{ransac::RansacResult, refine::refine_two_point, twopoint::BearingMatch};
use vio_math::{So3, Vec3};

fn ray(point: [f64; 3]) -> Vec3<f64> {
    let length = point.iter().map(|v| v * v).sum::<f64>().sqrt();
    Vec3::from_rows(point.map(|v| [v / length]))
}

/// Identity rotation and translation (1, 0, 0).
fn moved([x, y, z]: [f64; 3]) -> BearingMatch<f64> {
    BearingMatch {
        source: ray([x, y, z]),
        destination: ray([x + 1.0, y, z]),
    }
}

fn estimate(model: Vec3<f64>, inlier_count: usize) -> RansacResult<Vec3<f64>> {
    RansacResult {
        model,
        inlier_count,
        iteration: 7,
        candidate: 0,
    }
}

fn cost(matches: &[BearingMatch<f64>], model: &Vec3<f64>) -> f64 {
    let rotation = So3::<f64>::identity();
    let residual = |m: &BearingMatch<f64>| m.epipolar_residual(&rotation, model).unwrap();
    matches.iter().map(|m| residual(m).powi(2)).sum()
}

#[test]
fn refinement_recovers_the_translation_over_all_inliers() {
    let matches = [[0.0, 0.0, 2.0], [0.0, 1.0, 3.0], [1.0, -1.0, 4.0]].map(moved);
    let original = estimate(ray([1.0, 0.01, 0.0]), 3);
    let mut mask = [true; 3];
    let rotation = So3::identity();
    let refined = refine_two_point(&matches, &rotation, 0.5, original, &mut mask).unwrap();
    for (value, expected) in refined.model.into_rows().iter().zip([1.0, 0.0, 0.0]) {
        assert!((value[0] - expected).abs() < 1e-9);
    }
    assert_eq!((refined.inlier_count, refined.iteration), (3, 7));
    assert!(cost(&matches, &refined.model) < cost(&matches, &original.model));
}

#[test]
fn parallel_normals_keep_the_original_model_and_mask() {
    let matches = [moved([0.0, 1.0, 3.0]); 2];
    let original = estimate(ray([1.0, 0.01, 0.0]), 2);
    let mut mask = [true, true, false];
    let rotation = So3::identity();
    let kept = refine_two_point(&matches, &rotation, 0.5, original, &mut mask).unwrap();
    let bits = |m: Vec3<f64>| m.into_rows().map(|[v]| v.to_bits());
    assert_eq!(kept, original);
    assert_eq!(bits(kept.model), bits(original.model));
    assert_eq!(mask, [true, true, false]);
}

#[test]
fn a_refit_that_loses_inliers_is_rejected() {
    let mut matches = [[0.0, 0.0, 2.0], [0.0, 1.0, 3.0], [1.0, -1.0, 4.0], [1.0; 3]].map(moved);
    matches[3].destination = ray([1.0, 2.0, 1.0]);
    let original = estimate(ray([1.0, 0.0, 0.0]), 3);
    let mut mask = [true; 4];
    let rotation = So3::identity();
    let kept = refine_two_point(&matches, &rotation, 1e-8, original, &mut mask).unwrap();
    assert_eq!((kept, mask), (original, [true; 4]));
}

#[test]
fn seeded_noise_refit_lowers_the_summed_squared_residual() {
    use vio_frontend::ransac::{XorShift64, DEFAULT_SEED};

    let mut rng = XorShift64::new(DEFAULT_SEED);
    let mut noise = || ((rng.next_u64() >> 11) as f64 / (1_u64 << 53) as f64 - 0.5) * 2e-2;
    let matches = core::array::from_fn::<_, 12, _>(|i| {
        let point = [i as f64 - 5.0, (i % 5) as f64 - 2.0, 3.0 + (i % 3) as f64];
        let mut pair = moved(point);
        let destination = pair.destination.into_rows();
        pair.destination = ray(destination.map(|[v]| v + noise()));
        pair
    });
    let rotation = So3::identity();
    let model = matches[0].translation_direction(&matches[1], &rotation);
    let original = estimate(model.unwrap(), 12);
    let mut mask = [true; 12];
    let refined = refine_two_point(&matches, &rotation, 2.0, original, &mut mask).unwrap();
    assert_eq!((refined.inlier_count, mask), (12, [true; 12]));
    assert!(cost(&matches, &refined.model) < cost(&matches, &original.model));
}

#[test]
fn symmetric_normals_refit_to_the_smallest_eigenvector() {
    let matches = [
        ([0.0, 0.0, 1.0], [1.0, -1.0, 0.0]),
        ([0.0, 0.0, 1.0], [1.0, 1.0, 1.0]),
        ([1.0, 0.0, 0.0], [2.0, 3.0, 0.0]),
    ]
    .map(|(source, destination)| BearingMatch {
        source: ray(source),
        destination: ray(destination),
    });
    let original = estimate(ray([1.0, -0.9, 0.0]), 3);
    let mut mask = [true; 3];
    let rotation = So3::identity();
    let refined = refine_two_point(&matches, &rotation, 1.0, original, &mut mask).unwrap();
    let half = 0.5_f64.sqrt();
    for (value, expected) in refined.model.into_rows().iter().zip([half, -half, 0.0]) {
        assert!((value[0] - expected).abs() < 1e-9, "{:?}", refined.model);
    }
    assert!(cost(&matches, &refined.model) < cost(&matches, &original.model));
}
