use vio_frontend::track_table::{TrackTable, TrackTableError};

#[test]
fn issues_identities_in_order_until_full() {
    let mut table = TrackTable::<2>::new();
    assert_eq!(table.insert((8.0, 8.0)).unwrap().value(), 0);
    assert_eq!(table.insert((24.0, 8.0)).unwrap().value(), 1);
    assert_eq!(table.insert((1.0, 1.0)), Err(TrackTableError::Full));
    assert_eq!(table.tracks().count(), 2);
}

#[test]
fn advance_ages_a_track_inserted_in_the_same_frame() {
    let mut table = TrackTable::<1>::new();
    table.insert((8.0, 8.0)).unwrap();
    table.advance();
    assert_eq!(table.tracks().next().unwrap().age(), 1);
}
