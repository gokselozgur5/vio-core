use vio_frontend::klt::{track, track_forward_backward, KltError};
use vio_frontend::pyramid::{build_pyramid, pyramid_len, GrayImage};

const SIDE: usize = 67;
const SIZE: (usize, usize) = (SIDE, SIDE);

fn rasterize(mut intensity: impl FnMut(f64, f64) -> f64) -> [u8; SIDE * SIDE] {
    core::array::from_fn(|i| intensity((i % SIDE) as f64, (i / SIDE) as f64).round() as u8)
}

fn texture(x: f64, y: f64) -> f64 {
    115.0 + 28.0 * (0.24 * x).sin() + 31.0 * (0.19 * y).cos() + 19.0 * (0.14 * (x + y)).sin()
}

fn pyramid<'a>(pixels: &'a [u8], storage: &'a mut Vec<u8>) -> Vec<GrayImage<'a>> {
    storage.resize(pyramid_len(SIZE, 3).unwrap(), 0);
    let base = GrayImage::new(pixels, SIZE, SIDE).unwrap();
    build_pyramid(base, 3, storage).unwrap().collect()
}

#[test]
fn measures_return_distance_in_level_zero_pixels() {
    let (at, dx, dy) = ((33.2, 31.4), 1.35, -0.65);
    let (before, after) = (
        rasterize(texture),
        rasterize(|x, y| texture(x - dx, y - dy)),
    );
    let (mut before_levels, mut after_levels) = (Vec::new(), Vec::new());
    let reference = pyramid(&before, &mut before_levels);
    let target = pyramid(&after, &mut after_levels);
    let forward = track(&reference, &target, at, at).unwrap();
    let returned = track(&target, &reference, forward, forward).unwrap();
    let expected = (returned.0 - at.0).hypot(returned.1 - at.1);
    assert!(expected > 1e-6 && expected < 0.2);

    let run = |limit| track_forward_backward(&reference, &target, at, at, limit);
    let (position, distance) = run(0.2).unwrap();
    assert!((position.0 - at.0 - dx).abs() < 0.12);
    assert!((position.1 - at.1 - dy).abs() < 0.12);
    assert!((distance - expected).abs() < 1e-9);
    for limit in [expected / 2.0, -1.0, f64::NAN] {
        assert_eq!(run(limit), Err(KltError::Diverged));
    }
}
