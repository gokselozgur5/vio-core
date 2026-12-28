#![forbid(unsafe_code)]

use vio_frontend::pyramid::{build_pyramid, pyramid_len, GrayImage};
use vio_frontend::track_table::TrackTable;
use vio_frontend::tracking::{advance_tracks, TrackingError};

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
fn follows_the_shift_and_never_reuses_a_removed_identity() {
    let (dx, dy) = (1.35, -0.65);
    // From the second frame on a flat area covers the left of the image.
    let frame = |k: u32| {
        let s = f64::from(k);
        rasterize(|x, y| match k > 0 && x < 24.0 {
            true => 60.0,
            false => texture(x - s * dx, y - s * dy),
        })
    };
    let mut table = TrackTable::<2>::new();
    let covered = table.insert((12.0, 32.0)).unwrap();
    let textured = table.insert((45.0, 32.0)).unwrap();
    for k in 0..3 {
        let (before, after) = (frame(k), frame(k + 1));
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let (reference, target) = (pyramid(&before, &mut a), pyramid(&after, &mut b));
        assert_eq!(advance_tracks(&mut table, &reference, &target, 0.2), Ok(1));
    }
    assert!(table.get(covered).is_none());
    let track = table.get(textured).unwrap();
    let (x, y) = track.position();
    assert!((x - 45.0 - 3.0 * dx).abs() < 0.3 && (y - 32.0 - 3.0 * dy).abs() < 0.3);
    assert_eq!(track.age(), 3);
    let later = table.insert((30.0, 30.0)).unwrap();
    assert!(later != covered && later != textured);
}

#[test]
fn leaves_the_table_untouched_on_an_argument_error() {
    let pixels = rasterize(texture);
    let level = [GrayImage::new(&pixels, SIZE, SIDE).unwrap()];
    let mut table = TrackTable::<2>::new();
    table.insert((20.0, 32.0)).unwrap();
    table.insert((45.0, 32.0)).unwrap();
    table.advance();
    let before: Vec<_> = table.tracks().copied().collect();
    for limit in [f64::NAN, f64::INFINITY, -1.0] {
        let result = advance_tracks(&mut table, &level, &level, limit);
        assert_eq!(result, Err(TrackingError::InvalidLimit));
    }
    let result = advance_tracks(&mut table, &[], &[], 0.2);
    assert_eq!(result, Err(TrackingError::InvalidPyramid));
    assert!(table.tracks().copied().eq(before));
    let mut empty = TrackTable::<2>::new();
    assert_eq!(advance_tracks(&mut empty, &[], &[], 0.2), Ok(0));
}

#[test]
fn removes_a_covered_track_at_a_tight_and_a_loose_limit() {
    let before = rasterize(|x, y| {
        let local_x = if x < 34.0 { x - 21.0 } else { x - 45.0 };
        (35.0 + local_x.powi(2) + (y - 32.0).powi(2)).min(230.0)
    });
    // Both features move two pixels right; a flat edge covers the lower left one.
    let after = rasterize(|x, y| {
        if x < 34.0 && y >= 29.0 {
            60.0
        } else {
            f64::from(before[y as usize * SIDE + (x as usize).saturating_sub(2)])
        }
    });
    let reference = [GrayImage::new(&before, SIZE, SIDE).unwrap()];
    let target = [GrayImage::new(&after, SIZE, SIDE).unwrap()];
    let mut table = TrackTable::<2>::new();
    let covered = table.insert((21.0, 32.0)).unwrap();
    let visible = table.insert((45.0, 32.0)).unwrap();
    let mut loose = table.clone();

    assert_eq!(advance_tracks(&mut table, &reference, &target, 0.2), Ok(1));
    assert!(table.get(covered).is_none());
    let (x, y) = table.get(visible).unwrap().position();
    assert!((x - 47.0).hypot(y - 32.0) < 0.01);

    // The forward pass rejects the covered patch, so a loose limit drops it too.
    assert_eq!(advance_tracks(&mut loose, &reference, &target, 2.0), Ok(1));
    assert!(loose.get(covered).is_none());
}
