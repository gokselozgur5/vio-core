#![forbid(unsafe_code)]

use vio_frontend::fast::FastCorner;
use vio_frontend::grid::FeatureGrid;
use vio_frontend::pyramid::GrayImage;
use vio_frontend::track_table::TrackTable;
use vio_frontend::tracking::{advance_tracks, detect_tracks};

const SIDE: usize = 67;
const NONE: FastCorner = FastCorner {
    x: 0,
    y: 0,
    score: 0,
};

/// Bright squares on a dark ground. The first one has corners at x = 3, inside
/// the FAST ring but too close to the border for the tracker.
fn squares() -> [u8; SIDE * SIDE] {
    core::array::from_fn(|i| {
        let (x, y) = (i % SIDE, i / SIDE);
        let origins = [(3, 30), (20, 12), (45, 14), (24, 44), (48, 46)];
        let inside = |&(a, b): &(usize, usize)| (a..a + 9).contains(&x) && (b..b + 9).contains(&y);
        match origins.iter().any(inside) {
            true => 200,
            false => 40,
        }
    })
}

fn image(pixels: &[u8]) -> GrayImage<'_> {
    GrayImage::new(pixels, (SIDE, SIDE), SIDE).unwrap()
}

#[test]
fn fills_free_cells_over_several_frames() {
    let clear = squares();
    let clear = image(&clear);
    let grid = FeatureGrid::new(clear, (16, 16)).unwrap();
    let mut table = TrackTable::<32>::new();
    let (mut corners, mut selected) = ([NONE; 128], [NONE; 32]);
    let mut detect = |table: &mut TrackTable<32>| {
        detect_tracks(table, clear, &grid, 20, &mut corners, &mut selected).unwrap()
    };
    let added = detect(&mut table);
    assert!(added > 4);
    let kept = advance_tracks(&mut table, &[clear], &[clear], 0.2);
    assert_eq!(kept, Ok(added));
    assert_eq!(detect(&mut table), 0);
}
