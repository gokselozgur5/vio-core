use vio_frontend::klt::{track, track_forward_backward, KltError};
use vio_frontend::pyramid::{build_pyramid, pyramid_len, GrayImage};
use vio_frontend::stereo::{match_stereo, StereoMatchConfig, StereoMatchError};
use vio_math::VioError;

const SIDE: usize = 67;
const SIZE: (usize, usize) = (SIDE, SIDE);
const CONFIG: StereoMatchConfig = StereoMatchConfig {
    min_disparity: 0.0,
    max_disparity: 8.0,
    max_row_error: 0.5,
    max_return_distance: 0.2,
};

fn texture(x: f64, y: f64) -> f64 {
    115.0 + 28.0 * (0.24 * x).sin() + 31.0 * (0.19 * y).cos() + 19.0 * (0.14 * (x + y)).sin()
}

fn rasterize(mut intensity: impl FnMut(f64, f64) -> f64) -> [u8; SIDE * SIDE] {
    core::array::from_fn(|i| intensity((i % SIDE) as f64, (i / SIDE) as f64).round() as u8)
}

fn pyramid<'a>(pixels: &'a [u8], storage: &'a mut Vec<u8>) -> Vec<GrayImage<'a>> {
    storage.resize(pyramid_len(SIZE, 3).unwrap(), 0);
    let base = GrayImage::new(pixels, SIZE, SIDE).unwrap();
    build_pyramid(base, 3, storage).unwrap().collect()
}

#[test]
fn recovers_a_subpixel_disparity() {
    let at = (33.2, 31.4);
    let (left, right) = (rasterize(texture), rasterize(|x, y| texture(x + 4.35, y)));
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let (left, right) = (pyramid(&left, &mut a), pyramid(&right, &mut b));
    let found = match_stereo(&left, &right, at, 4.0, CONFIG).unwrap();
    assert!((found.disparity - 4.35).abs() < 0.1);
    assert_eq!(found.disparity, at.0 - found.right.0);
    assert!((found.right.1 - at.1).abs() < 0.1);
}

#[test]
fn rejects_a_vertical_shift_the_tracker_accepts() {
    let at = (33.2, 31.4);
    for shift in [-1.5, 1.5] {
        let (left, right) = (
            rasterize(texture),
            rasterize(|x, y| texture(x + 4.35, y + shift)),
        );
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let (left, right) = (pyramid(&left, &mut a), pyramid(&right, &mut b));
        assert!(track_forward_backward(&left, &right, at, (at.0 - 4.0, at.1), 0.2).is_ok());
        assert_eq!(
            match_stereo(&left, &right, at, 4.0, CONFIG),
            Err(StereoMatchError::RowMismatch),
            "shift {shift}"
        );
    }
}

#[test]
fn rejects_covered_features_and_centers_outside_the_image() {
    let left = rasterize(texture);
    let covered = rasterize(|_, _| 60.0);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let (left, covered) = (pyramid(&left, &mut a), pyramid(&covered, &mut b));
    assert_eq!(
        match_stereo(&left, &covered, (33.2, 31.4), 4.0, CONFIG),
        Err(StereoMatchError::Track(KltError::Diverged))
    );
    let near = match_stereo(&left, &left, (2.0, 31.4), 0.0, CONFIG).unwrap();
    assert!((near.right.0 - 2.0).hypot(near.right.1 - 31.4) < 0.1);
    assert!(matches!(
        match_stereo(&left, &left, (-0.5, 31.4), 0.0, CONFIG),
        Err(StereoMatchError::Track(KltError::Sampling(_)))
    ));
}

#[test]
fn keeps_bounds_inclusive_and_refuses_bad_values() {
    let at = (33.2, 31.4);
    let (left, right) = (rasterize(texture), rasterize(|x, y| texture(x + 4.35, y)));
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let (left, right) = (pyramid(&left, &mut a), pyramid(&right, &mut b));
    let run = |predicted, config| match_stereo(&left, &right, at, predicted, config);
    let found = run(4.0, CONFIG).unwrap();
    let mut config = CONFIG;
    config.min_disparity = found.disparity;
    config.max_disparity = found.disparity;
    config.max_row_error = (found.right.1 - at.1).abs();
    assert_eq!(run(4.0, config), Ok(found));
    for (min, max) in [(0.0, 4.0), (5.0, 8.0)] {
        (config.min_disparity, config.max_disparity) = (min, max);
        assert_eq!(run(4.0, config), Err(StereoMatchError::DisparityOutOfRange));
    }
    let invalid = |error| Err(StereoMatchError::InvalidInput(error));
    (config.min_disparity, config.max_disparity) = (5.0, 4.0);
    assert_eq!(run(4.0, config), invalid(VioError::InvalidParameter));
    config = CONFIG;
    config.max_row_error = -1.0;
    assert_eq!(run(4.0, config), invalid(VioError::InvalidParameter));
    assert_eq!(run(f64::NAN, CONFIG), invalid(VioError::NonFiniteInput));
}

#[test]
fn matches_at_the_true_disparity_beside_an_occluder() {
    let at = (33.2, 31.4);
    let left = rasterize(texture);
    let right = rasterize(|x, y| if x < 20.0 { 60.0 } else { texture(x + 4.35, y) });
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let (left, right) = (pyramid(&left, &mut a), pyramid(&right, &mut b));
    assert!(track(&left, &right, at, (at.0 - 4.0, at.1)).is_ok());
    let found = match_stereo(&left, &right, at, 4.0, CONFIG).unwrap();
    assert!((found.disparity - 4.35).abs() < 0.1);
    assert!((found.right.1 - at.1).abs() < 0.1);
}

#[test]
fn rejects_an_occluded_feature_that_returns_too_far() {
    let left = rasterize(|x, y| (35.0 + (x - 45.0).powi(2) + (y - 32.0).powi(2)).min(230.0));
    // The right view moves two pixels left, and a flat edge covers its lower part.
    let right = rasterize(|x, y| match y >= 30.0 {
        true => 60.0,
        false => f64::from(left[y as usize * SIDE + (x as usize + 2).min(SIDE - 1)]),
    });
    let reference = [GrayImage::new(&left, SIZE, SIDE).unwrap()];
    let target = [GrayImage::new(&right, SIZE, SIDE).unwrap()];
    let at = (45.0, 32.0);
    let run = |max_return_distance| {
        let config = StereoMatchConfig {
            max_row_error: 2.0,
            max_return_distance,
            ..CONFIG
        };
        match_stereo(&reference, &target, at, 0.0, config)
    };
    assert!(track(&reference, &target, at, at).is_ok());
    assert_eq!(run(0.2), Err(StereoMatchError::Track(KltError::Diverged)));
    assert!(run(2.0).is_ok());
}
