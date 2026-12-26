use vio_frontend::track_table::{Track, TrackId, TrackTable, TrackTableError};

const CELLS: [(f64, f64); 4] = [(8.0, 8.0), (24.0, 8.0), (8.0, 24.0), (24.0, 24.0)];

fn four_tracks_of_age_five() -> (TrackTable<4>, [TrackId; 4]) {
    let mut table = TrackTable::new();
    let ids = CELLS.map(|position| table.insert(position).unwrap());
    for _ in 0..5 {
        table.advance();
    }
    (table, ids)
}

fn life(table: &TrackTable<4>) -> Vec<(u64, u32)> {
    table.tracks().map(|t| (t.id().value(), t.age())).collect()
}

#[test]
fn replenished_slots_get_new_identities_and_survivors_keep_theirs() {
    let (mut table, ids) = four_tracks_of_age_five();
    assert_eq!(life(&table), [(0, 5), (1, 5), (2, 5), (3, 5)]);

    table.remove(ids[1]).unwrap();
    table.remove(ids[2]).unwrap();
    let fourth = table.insert(CELLS[1]).unwrap();
    let fifth = table.insert(CELLS[2]).unwrap();
    assert_eq!((fourth.value(), fifth.value()), (4, 5));
    table.advance();

    // A track created before an advance ages on that same advance.
    assert_eq!(life(&table), [(0, 6), (4, 1), (5, 1), (3, 6)]);
}

#[test]
fn stale_observation_is_rejected_and_changes_nothing() {
    let (mut table, ids) = four_tracks_of_age_five();
    table.remove(ids[1]).unwrap();
    let replacement = table.insert(CELLS[1]).unwrap();
    let before: Vec<Track> = table.tracks().copied().collect();

    let stale = TrackTableError::UnknownTrack(ids[1]);
    assert_eq!(table.observe(ids[1], (1.0, 1.0)), Err(stale));
    assert_eq!(table.remove(ids[1]), Err(stale));
    assert!(table.tracks().eq(before.iter()));

    table.observe(replacement, (25.0, 9.0)).unwrap();
    assert_eq!(table.get(replacement).unwrap().position(), (25.0, 9.0));
}

#[test]
fn full_table_and_non_finite_positions_change_nothing() {
    let (mut table, ids) = four_tracks_of_age_five();
    let before: Vec<Track> = table.tracks().copied().collect();

    assert_eq!(table.insert((1.0, 1.0)), Err(TrackTableError::Full));
    assert_eq!(
        table.observe(ids[0], (f64::NAN, 1.0)),
        Err(TrackTableError::NonFinitePosition)
    );
    assert!(table.tracks().eq(before.iter()));

    table.remove(ids[0]).unwrap();
    assert_eq!(
        table.insert((1.0, f64::INFINITY)),
        Err(TrackTableError::NonFinitePosition)
    );
    // A rejected insert does not consume an identifier.
    assert_eq!(table.insert(CELLS[0]).unwrap().value(), 4);
}
