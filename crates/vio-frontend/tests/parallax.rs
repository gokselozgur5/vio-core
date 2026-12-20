use vio_frontend::klt::track;
use vio_frontend::parallax::{select_keyframe, KeyframeConfig, KeyframeDecision};
use vio_frontend::pyramid::GrayImage;
use vio_frontend::twopoint::BearingMatch;
use vio_math::{So3, Vec3};

const SIDE: usize = 67;

fn texture(x: f64, y: f64) -> f64 {
    115.0 + 28.0 * (0.24 * x).sin() + 31.0 * (0.19 * y).cos() + 19.0 * (0.14 * (x + y)).sin()
}

fn tracked_matches(shift: f64) -> [BearingMatch<f64>; 16] {
    let raster = |dx: f64| {
        core::array::from_fn::<u8, { SIDE * SIDE }, _>(|i| {
            texture((i % SIDE) as f64 - dx, (i / SIDE) as f64).round() as u8
        })
    };
    let (reference, target) = (raster(0.0), raster(shift));
    let reference = GrayImage::new(&reference, (SIDE, SIDE), SIDE).unwrap();
    let target = GrayImage::new(&target, (SIDE, SIDE), SIDE).unwrap();
    core::array::from_fn(|i| {
        let origin = (16.0 + 8.0 * (i % 4) as f64, 16.0 + 8.0 * (i / 4) as f64);
        let tracked = track(&[reference], &[target], origin, origin).unwrap();
        let ray =
            |u: f64, v: f64| Vec3::from_rows([[(u - 33.0) / 200.0], [(v - 33.0) / 200.0], [1.0]]);
        BearingMatch {
            source: ray(origin.0, origin.1),
            destination: ray(tracked.0, tracked.1),
        }
    })
}

fn decide(shift: f64) -> KeyframeDecision {
    let config = KeyframeConfig {
        min_inliers: 12,
        min_parallax_rad: 0.5_f64.to_radians(),
    };
    select_keyframe(
        &tracked_matches(shift),
        &[true; 16],
        &So3::identity(),
        config,
        &mut [0.0; 16],
    )
    .unwrap()
}

#[test]
fn equal_counts_split_on_median_parallax() {
    let (low, high) = (decide(0.2), decide(4.0));
    assert_eq!(low.inlier_count, high.inlier_count);
    assert!(low.median_parallax_rad < 0.5_f64.to_radians());
    assert!(high.median_parallax_rad > 0.5_f64.to_radians());
    assert!(!low.select && high.select);
}

fn ray(point: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(point.map(|value| [value]))
}

fn angled(degrees: f64) -> [BearingMatch<f64>; 13] {
    let angle = degrees.to_radians();
    [BearingMatch {
        source: ray([0.0, 0.0, 1.0]),
        destination: ray([angle.sin(), 0.0, angle.cos()]),
    }; 13]
}

#[test]
fn rejects_invalid_sets_and_keeps_threshold_equality() {
    use vio_frontend::parallax::KeyframeError;
    use vio_math::VioError;

    let probe = KeyframeConfig {
        min_inliers: 12,
        min_parallax_rad: 1e-9,
    };
    let rotation = So3::<f64>::identity();
    let inliers = [true; 13];
    let mut scratch = [0.0; 13];
    assert_eq!(
        select_keyframe(&[], &[], &rotation, probe, &mut scratch),
        Err(KeyframeError::EmptyCorrespondences)
    );
    let mut matches = angled(0.5);
    matches[0].source = ray([0.0, f64::NAN, 1.0]);
    assert_eq!(
        select_keyframe(&matches, &inliers, &rotation, probe, &mut scratch),
        Err(KeyframeError::InvalidInput(VioError::NonFiniteInput))
    );
    let matches = angled(0.5);
    let measured = select_keyframe(&matches, &inliers, &rotation, probe, &mut scratch).unwrap();
    let equal = KeyframeConfig {
        min_parallax_rad: measured.median_parallax_rad,
        ..probe
    };
    let first = select_keyframe(&matches, &inliers, &rotation, equal, &mut scratch).unwrap();
    let second = select_keyframe(&matches, &inliers, &rotation, equal, &mut scratch).unwrap();
    assert_eq!(first, second);
    assert!(first.select);
}
