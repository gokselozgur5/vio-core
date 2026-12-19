use vio_frontend::{
    ransac::{two_point, RansacConfig, XorShift64},
    twopoint::BearingMatch,
};
use vio_math::{Matrix, So3, Vec3};

fn ray(point: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(point.map(|value| [value]))
}

#[test]
fn known_rotation_replays_translation_with_outliers() {
    let rotation = So3::<f64>::from_matrix(Matrix::from_rows([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ]))
    .unwrap();
    let matches = core::array::from_fn::<_, 12, _>(|i| {
        let x = i as f64 - 5.0;
        let z = 2.0 + (i % 3) as f64;
        let outlier = if i % 4 == 0 { 2.0 } else { 0.0 };
        BearingMatch {
            source: ray([x, 0.3 * x, z]),
            destination: ray([1.0 - 0.3 * x, x + outlier, z]),
        }
    });
    let config = RansacConfig {
        iterations: 32,
        threshold: 1e-8,
    };
    let replay = || {
        let mut mask = [false; 13];
        let result = two_point(
            &matches,
            &rotation,
            config,
            &mut XorShift64::new(13),
            &mut mask,
        )
        .unwrap();
        (result, mask)
    };
    let (result, mask) = replay();
    assert_eq!((result, mask), replay());
    assert_eq!(result.inlier_count, 9);
    assert_eq!(mask, core::array::from_fn(|i| i < 12 && i % 4 != 0));
    assert!((result.model.into_rows()[0][0].abs() - 1.0).abs() < 1e-12);
}
