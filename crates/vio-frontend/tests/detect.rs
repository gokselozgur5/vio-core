#![forbid(unsafe_code)]

use vio_frontend::fast::{FastCorner, FastError};
use vio_frontend::grid::{FeatureGrid, GridError};
use vio_frontend::pyramid::GrayImage;
use vio_frontend::track_table::{TrackId, TrackTable};
use vio_frontend::tracking::{advance_tracks, detect_tracks, DetectionError};

const SIDE: usize = 67;
const NONE: FastCorner = FastCorner {
    x: 0,
    y: 0,
    score: 0,
};

/// Bright squares on a dark ground. The first one has corners at x = 3, inside
/// the FAST ring but too close to the border for the tracker.
fn squares(covered: bool) -> [u8; SIDE * SIDE] {
    core::array::from_fn(|i| {
        let (x, y) = (i % SIDE, i / SIDE);
        let origins = [(3, 30), (20, 12), (45, 14), (24, 44), (48, 46)];
        let inside = |&(a, b): &(usize, usize)| (a..a + 9).contains(&x) && (b..b + 9).contains(&y);
        match origins.iter().any(inside) && !(covered && x >= 38) {
            true => 200,
            false => 40,
        }
    })
}

fn image(pixels: &[u8]) -> GrayImage<'_> {
    GrayImage::new(pixels, (SIDE, SIDE), SIDE).unwrap()
}

fn ids<const N: usize>(table: &TrackTable<N>) -> Vec<TrackId> {
    table.tracks().map(|track| track.id()).collect()
}

#[test]
fn fills_free_cells_over_several_frames() {
    let (clear, covered) = (squares(false), squares(true));
    let (clear, covered) = (image(&clear), image(&covered));
    let grid = FeatureGrid::new(clear, (16, 16)).unwrap();
    let mut table = TrackTable::<32>::new();
    let (mut corners, mut selected) = ([NONE; 128], [NONE; 32]);
    let mut detect = |table: &mut TrackTable<32>| {
        detect_tracks(table, clear, &grid, 20, &mut corners, &mut selected).unwrap()
    };
    let added = detect(&mut table);
    assert!(added > 4);
    let first = ids(&table);
    let kept = advance_tracks(&mut table, &[clear], &[clear], 0.2);
    assert_eq!(kept, Ok(added));
    assert_eq!(detect(&mut table), 0);
    let kept = advance_tracks(&mut table, &[clear], &[covered], 0.2).unwrap();
    assert!(kept > 0 && kept < added);
    let survivors = ids(&table);
    assert!(survivors.iter().all(|id| first.contains(id)));
    let refilled = detect(&mut table);
    assert!(refilled > 0);
    let fresh = ids(&table).into_iter().filter(|id| !survivors.contains(id));
    assert!(fresh.clone().all(|id| !first.contains(&id)));
    assert_eq!(fresh.count(), refilled);
}

#[test]
fn reports_short_buffers_and_stops_on_a_full_table() {
    let clear = squares(false);
    let clear = image(&clear);
    let grid = FeatureGrid::new(clear, (16, 16)).unwrap();
    let (mut corners, mut selected) = ([NONE; 128], [NONE; 32]);
    let mut table = TrackTable::<2>::new();
    let result = detect_tracks(
        &mut table,
        clear,
        &grid,
        20,
        &mut corners[..1],
        &mut selected,
    );
    let short = DetectionError::Fast(FastError::OutputTooShort);
    assert_eq!(result, Err(short));
    let result = detect_tracks(&mut table, clear, &grid, 20, &mut corners, &mut []);
    let short = DetectionError::Grid(GridError::OutputTooShort);
    assert_eq!(result, Err(short));
    assert_eq!(table.tracks().count(), 0);
    let result = detect_tracks(&mut table, clear, &grid, 20, &mut corners, &mut selected);
    assert_eq!(result, Ok(2));
}
