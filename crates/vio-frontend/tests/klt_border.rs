use vio_frontend::klt::{track, track_with_skips};
use vio_frontend::pyramid::{build_pyramid, pyramid_len, GrayImage};

const SIZE: (usize, usize) = (752, 480);

fn noise(x: i64, y: i64, seed: u64) -> f64 {
    let mut h = seed ^ (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= (y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((h ^ (h >> 31)) % 1024) as f64 / 1023.0 - 0.5
}

/// Fixed-seed value noise with more amplitude at longer wavelengths.
fn texture(x: f64, y: f64) -> f64 {
    let octaves = [(4.0, 30.0), (8.0, 40.0), (16.0, 50.0), (32.0, 60.0), (64.0, 70.0)];
    let mut value = 128.0;
    for (seed, (cell, amplitude)) in octaves.into_iter().enumerate() {
        let (gx, gy) = (x / cell, y / cell);
        let (ix, iy) = (gx.floor() as i64, gy.floor() as i64);
        let (u, v) = (gx - ix as f64, gy - iy as f64);
        let (u, v) = (u * u * (3.0 - 2.0 * u), v * v * (3.0 - 2.0 * v));
        let at = |dx, dy| noise(ix + dx, iy + dy, seed as u64 + 683);
        let top = at(0, 0) + u * (at(1, 0) - at(0, 0));
        let bottom = at(0, 1) + u * (at(1, 1) - at(0, 1));
        value += amplitude * (top + v * (bottom - top));
    }
    value.clamp(0.0, 255.0)
}

/// Renders the texture moved right by `dx` pixels.
fn image(dx: f64) -> Vec<u8> {
    (0..SIZE.0 * SIZE.1)
        .map(|i| texture((i % SIZE.0) as f64 - dx, (i / SIZE.0) as f64).round() as u8)
        .collect()
}

fn storage() -> Vec<u8> {
    vec![0; pyramid_len(SIZE, 4).unwrap()]
}

fn pyramid<'a>(pixels: &[u8], storage: &'a mut [u8]) -> Vec<GrayImage<'a>> {
    let image = GrayImage::new(pixels, SIZE, SIZE.0).unwrap();
    build_pyramid(image, 4, storage).unwrap().collect()
}

#[test]
fn tracks_a_feature_close_to_the_border() {
    let (mut a, mut b) = (storage(), storage());
    let reference = pyramid(&image(0.0), &mut a);
    let target = pyramid(&image(0.25), &mut b);
    for at in [(12.0, 240.0), (739.0, 240.0), (376.0, 12.0), (376.0, 467.0)] {
        let ((x, y), skipped) = track_with_skips(&reference, &target, at, at).unwrap();
        assert!(skipped >= 1, "{at:?}");
        assert_eq!(track(&reference, &target, at, at), Ok((x, y)));
        assert!((x - at.0 - 0.25).abs() < 0.1, "{at:?}: x={x}");
        assert!((y - at.1).abs() < 0.1, "{at:?}: y={y}");
    }
}
