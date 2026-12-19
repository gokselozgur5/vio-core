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

#[test]
fn unknown_rotation_replays_essential_candidate_order() {
    use vio_frontend::ransac::five_point;

    let points = [
        [0.3, -0.4, 2.0],
        [-0.7, 0.2, 3.3],
        [0.2, 1.0, 4.0],
        [0.8, 0.9, 2.4],
        [-1.0, -0.8, 5.1],
        [0.4, -0.9, 3.5],
        [-0.6, 0.8, 2.7],
        [0.7, 0.1, 4.6],
        [1.0, -0.5, 3.2],
    ];
    let matches = core::array::from_fn::<_, 9, _>(|i| {
        let [x, y, z] = points[i];
        let offset = if i == 1 || i == 6 { 1.5 } else { 0.0 };
        BearingMatch {
            source: ray(points[i]),
            destination: ray([
                0.8 * x - 0.6 * y + 0.3 + offset,
                0.6 * x + 0.8 * y - 0.2,
                z + 0.6,
            ]),
        }
    });
    let replay = || {
        let config = RansacConfig {
            iterations: 48,
            threshold: 1e-7,
        };
        let mut mask = [false; 9];
        let result = five_point(&matches, config, &mut XorShift64::default(), &mut mask).unwrap();
        (result, mask)
    };
    let (result, mask) = replay();
    let (replayed, replayed_mask) = replay();
    assert_eq!((result, mask), (replayed, replayed_mask));
    assert_eq!(
        result.model.into_rows().map(|r| r.map(f64::to_bits)),
        replayed.model.into_rows().map(|r| r.map(f64::to_bits))
    );
    assert_eq!(result.inlier_count, 7);
    assert_eq!(
        mask,
        [true, false, true, true, true, true, false, true, true]
    );
}
