use vio_frontend::klt::track;
use vio_frontend::pyramid::{build_pyramid, pyramid_len, GrayImage};

const SIDE: usize = 67;
const SIZE: (usize, usize) = (SIDE, SIDE);

fn rasterize(mut intensity: impl FnMut(f64, f64) -> f64) -> [u8; SIDE * SIDE] {
    core::array::from_fn(|i| intensity((i % SIDE) as f64, (i / SIDE) as f64).round() as u8)
}

fn texture(x: f64, y: f64) -> f64 {
    115.0 + 28.0 * (0.24 * x).sin() + 31.0 * (0.19 * y).cos() + 19.0 * (0.14 * (x + y)).sin()
}

#[test]
fn recovers_an_independently_sampled_subpixel_translation_at_multiple_depths() {
    let (dx, dy) = (1.35, -0.65);
    let feature = (33.2, 31.4);
    let reference = rasterize(texture);
    let target = rasterize(|x, y| texture(x - dx, y - dy));
    let reference = GrayImage::new(&reference, SIZE, SIDE).unwrap();
    let target = GrayImage::new(&target, SIZE, SIDE).unwrap();
    for depth in 1..=3 {
        let len = pyramid_len(SIZE, depth).unwrap();
        let mut reference_storage = vec![0; len];
        let mut target_storage = vec![0; len];
        let reference: Vec<_> = build_pyramid(reference, depth, &mut reference_storage)
            .unwrap()
            .collect();
        let target: Vec<_> = build_pyramid(target, depth, &mut target_storage)
            .unwrap()
            .collect();
        let (x, y) = track(&reference, &target, feature, feature).unwrap();
        assert!((x - (feature.0 + dx)).abs() < 0.12, "depth {depth}, x={x}");
        assert!((y - (feature.1 + dy)).abs() < 0.12, "depth {depth}, y={y}");
    }
}
