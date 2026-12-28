use vio_frontend::fast::{detect_corners, FastCorner};
use vio_frontend::grid::FeatureGrid;
use vio_frontend::klt::{track, track_forward_backward, track_with_skips, KltError};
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
    let octaves = [
        (4.0, 30.0),
        (8.0, 40.0),
        (16.0, 50.0),
        (32.0, 60.0),
        (64.0, 70.0),
    ];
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
fn tracks_a_feature_close_to_the_border_on_every_level() {
    let (mut a, mut b) = (storage(), storage());
    let reference = pyramid(&image(0.0), &mut a);
    let target = pyramid(&image(0.25), &mut b);
    for at in [(12.0, 240.0), (739.0, 240.0), (376.0, 12.0), (376.0, 467.0)] {
        let ((x, y), skipped) = track_with_skips(&reference, &target, at, at).unwrap();
        assert_eq!(skipped, 0, "{at:?}");
        assert_eq!(track(&reference, &target, at, at), Ok((x, y)));
        assert!((x - at.0 - 0.25).abs() < 0.1, "{at:?}: x={x}");
        assert!((y - at.1).abs() < 0.1, "{at:?}: y={y}");
    }
    // Level three ends at x = 744, so this centre lies beyond it alone.
    let at = (746.0, 240.0);
    let ((x, y), skipped) = track_with_skips(&reference, &target, at, at).unwrap();
    assert_eq!(skipped, 1);
    assert!((x - 746.25).hypot(y - 240.0) < 0.1, "({x}, {y})");
}

#[test]
fn returns_from_a_coarsest_level_narrower_than_a_window() {
    // Level three of a 64 pixel image is 8 pixels wide.
    let size = (64, 64);
    let render = |dx: f64| -> Vec<u8> {
        (0..64 * 64)
            .map(|i| texture((i % 64) as f64 - dx, (i / 64) as f64).round() as u8)
            .collect()
    };
    // The reference is flat from column 20 on, around the forward match.
    let (mut still, moved) = (render(0.0), render(42.0));
    for (i, pixel) in still.iter_mut().enumerate() {
        if i % 64 >= 20 {
            *pixel = 128;
        }
    }
    let len = pyramid_len(size, 4).unwrap();
    let (mut a, mut b) = (vec![0; len], vec![0; len]);
    let build = |pixels, out| build_pyramid(GrayImage::new(pixels, size, 64).unwrap(), 4, out);
    let reference: Vec<_> = build(&still, &mut a).unwrap().collect();
    let target: Vec<_> = build(&moved, &mut b).unwrap().collect();
    // The predicted backward start, x = -0.5, is outside and the retry fails
    // too, so the third start is built for the narrow level.
    let result = track_forward_backward(&reference, &target, (3.0, 40.0), (48.5, 40.0), 0.5);
    assert!(result.is_err(), "{result:?}");
}

#[test]
fn retries_a_backward_pass_that_skipped_a_level_and_missed() {
    let (mut a, mut b) = (storage(), storage());
    let reference = pyramid(&image(0.0), &mut a);
    let target = pyramid(&image(7.0), &mut b);
    // The predicted backward start, 716, has no support at the coarsest level.
    let result = track_forward_backward(&reference, &target, (701.0, 40.0), (693.0, 40.0), 0.5);
    let ((x, y), _) = result.expect("the retry from the forward match returns");
    assert!((x - 708.0).hypot(y - 40.0) < 0.1, "({x}, {y})");
}

#[test]
fn does_not_retry_a_missed_backward_pass_that_skipped_no_level() {
    let (mut a, mut b) = (storage(), storage());
    let reference = pyramid(&image(0.0), &mut a);
    let target = pyramid(&image(7.0), &mut b);
    let result = track_forward_backward(&reference, &target, (110.0, 192.0), (140.0, 192.0), 0.5);
    assert_eq!(result, Err(KltError::Diverged));
}

#[test]
fn accepts_a_return_near_the_left_border_under_a_vertical_prediction() {
    let (mut a, mut b) = (storage(), storage());
    let reference = pyramid(&image(0.0), &mut a);
    let target = pyramid(&image(7.0), &mut b);
    let result = track_forward_backward(&reference, &target, (14.0, 120.0), (14.0, 144.0), 0.5);
    let ((x, y), _) = result.expect("the windows across the left border return");
    assert!((x - 21.0).hypot(y - 120.0) < 0.1, "({x}, {y})");
}

/// The strongest FAST corner of each 40 pixel cell of the reference.
fn corners(image: GrayImage<'_>) -> Vec<(f64, f64)> {
    let mut found = vec![
        FastCorner {
            x: 0,
            y: 0,
            score: 0
        };
        SIZE.0 * SIZE.1 / 4
    ];
    let count = detect_corners(image, 10, &mut found).unwrap();
    let grid = FeatureGrid::new(image, (40, 40)).unwrap();
    let mut kept = vec![found[0]; grid.output_capacity(count, 1).unwrap()];
    let count = grid.select(&found[..count], 1, &mut kept).unwrap();
    kept[..count]
        .iter()
        .map(|c| (c.x as f64, c.y as f64))
        .collect()
}

#[test]
fn keeps_the_accepted_shares() {
    let (mut a, mut b, mut c) = (storage(), storage(), storage());
    let reference = pyramid(&image(0.0), &mut a);
    let near = pyramid(&image(0.25), &mut b);
    let far = pyramid(&image(15.5), &mut c);
    let features = corners(reference[0]);
    let total = features.len();
    assert!(total >= 200, "only {total} features");

    let wrong = |(x, y): (f64, f64), at: (f64, f64), dx: f64| (x - at.0 - dx).hypot(y - at.1) > 1.0;
    let (mut tracked, mut plain, mut checked) = (0, 0, 0);
    for at in features {
        if let Ok(end) = track(&reference, &near, at, at) {
            tracked += usize::from(!wrong(end, at, 0.25));
        }
        if let Ok(end) = track(&reference, &far, at, at) {
            plain += usize::from(wrong(end, at, 15.5));
        }
        if let Ok((end, _)) = track_forward_backward(&reference, &far, at, at, 0.5) {
            checked += usize::from(wrong(end, at, 15.5));
        }
    }
    println!("total {total}, tracked {tracked}, wrong {plain}, checked wrong {checked}");
    assert!(tracked * 100 >= total * 95, "{tracked} of {total}");
    assert!(checked * 50 < total, "{checked} of {total}");
}
