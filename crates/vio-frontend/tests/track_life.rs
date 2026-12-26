use vio_frontend::track_table::{TrackId, TrackTable};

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
