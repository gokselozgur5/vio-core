//! Byte round trip and rejection of damaged vocabulary files.

use vio_loop::descriptor::DESCRIPTOR_BYTES;
use vio_loop::vocab::{TrainError, Vocabulary};
use vio_math::VioError;

const WORDS: [[u8; DESCRIPTOR_BYTES]; 4] = [
    [0x00; DESCRIPTOR_BYTES],
    [0x01; DESCRIPTOR_BYTES],
    [0xfe; DESCRIPTOR_BYTES],
    [0xff; DESCRIPTOR_BYTES],
];

fn trained() -> Vocabulary<8> {
    let words: [&[u8]; 4] = [&WORDS[0], &WORDS[1], &WORDS[2], &WORDS[3]];
    Vocabulary::train(&words, 2, 2).unwrap()
}

#[test]
fn round_trip_keeps_topology_and_word_assignments() {
    let original = trained();
    let mut bytes = [0; 1024];
    let size = original.write(&mut bytes).unwrap();
    let loaded = Vocabulary::<8>::read(&bytes[..size]).unwrap();
    for word in &WORDS {
        assert_eq!(loaded.query(word), original.query(word));
    }
    // Equal bytes mean equal node count, centres and child ranges.
    let mut again = [0; 1024];
    assert_eq!(loaded.write(&mut again), Ok(size));
    assert_eq!(again, bytes);
}

// Header offsets, then the fields of the root record that follows it.
const VERSION_AT: usize = 4;
const WIDTH_AT: usize = 8;
const COUNT_AT: usize = 12;
const ROOT_FIRST_CHILD_AT: usize = 16 + DESCRIPTOR_BYTES + 4;
const ROOT_CHILDREN_AT: usize = ROOT_FIRST_CHILD_AT + 4;

/// Error from reading the trained file after `damage` has edited it.
fn read_damaged(damage: impl FnOnce(&mut [u8])) -> Option<TrainError> {
    let mut bytes = [0; 1024];
    let size = trained().write(&mut bytes).unwrap();
    damage(&mut bytes[..size]);
    Vocabulary::<8>::read(&bytes[..size]).err()
}

fn set(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

const INVALID: Option<TrainError> = Some(TrainError::Invalid(VioError::InvalidParameter));

#[test]
fn rejects_a_wrong_length() {
    let mut bytes = [0; 1024];
    let size = trained().write(&mut bytes).unwrap();
    for length in [0, 15, size - 1, size + 1] {
        let read = Vocabulary::<8>::read(&bytes[..length]);
        assert_eq!(read.err(), INVALID, "length {length}");
    }
}

#[test]
fn rejects_an_incompatible_header() {
    assert_eq!(read_damaged(|bytes| bytes[0] ^= 1), INVALID);
    assert_eq!(read_damaged(|bytes| set(bytes, VERSION_AT, 2)), INVALID);
    let wide = DESCRIPTOR_BYTES as u32 + 1;
    assert_eq!(read_damaged(|bytes| set(bytes, WIDTH_AT, wide)), INVALID);
    assert_eq!(read_damaged(|bytes| set(bytes, COUNT_AT, 0)), INVALID);
}

#[test]
fn rejects_child_ranges_that_leave_the_tree_or_loop() {
    // The file holds 7 nodes, so 1 + 7 children passes the end.
    for children in [7, u32::MAX] {
        let read = read_damaged(|bytes| set(bytes, ROOT_CHILDREN_AT, children));
        assert_eq!(read, INVALID);
    }
    // A root listed as its own child would never reach a leaf.
    let read = read_damaged(|bytes| set(bytes, ROOT_FIRST_CHILD_AT, 0));
    assert_eq!(read, INVALID);
}

#[test]
fn reports_capacity_for_small_storage() {
    let full = Some(TrainError::CapacityExceeded);
    let mut bytes = [0; 1024];
    let size = trained().write(&mut bytes).unwrap();
    assert_eq!(Vocabulary::<6>::read(&bytes[..size]).err(), full);
    assert!(Vocabulary::<7>::read(&bytes[..size]).is_ok());

    let mut short = [0; 1024];
    let written = trained().write(&mut short[..size - 1]);
    assert_eq!(written.err(), full);
    assert_eq!(short, [0; 1024]);
}

/// Offset of the level field of node `index`; first child and count follow.
const fn fields_at(index: usize) -> usize {
    16 + index * (DESCRIPTOR_BYTES + 12) + DESCRIPTOR_BYTES
}

#[test]
fn rejects_nodes_that_do_not_form_one_tree() {
    let mut bytes = [0; 1024];
    let size = trained().write(&mut bytes).unwrap();
    let loaded = Vocabulary::<8>::read(&bytes[..size]).unwrap();
    assert_eq!(WORDS.map(|word| loaded.query(&word).unwrap()), [0, 2, 1, 3]);

    // Node 2 takes the children of node 1.
    let shared = read_damaged(|bytes| set(bytes, fields_at(2) + 4, 3));
    assert_eq!(shared, INVALID, "shared children");
    // Nodes 2, 5 and 6 lose their parent.
    let orphaned = read_damaged(|bytes| set(bytes, ROOT_CHILDREN_AT, 1));
    assert_eq!(orphaned, INVALID, "orphaned nodes");
    let deep = read_damaged(|bytes| set(bytes, fields_at(1), 9));
    assert_eq!(deep, INVALID, "wrong level");
}

#[test]
fn rejects_a_node_that_is_its_own_parent() {
    let mut bytes = [0; 1024];
    let single = Vocabulary::<8>::train(&[&WORDS[0]], 2, 2).unwrap();
    single.write(&mut bytes).unwrap();
    set(&mut bytes, COUNT_AT, 2);
    // Node 1 has level 0 and lists only itself; the root is a leaf.
    set(&mut bytes, fields_at(1) + 4, 1);
    set(&mut bytes, fields_at(1) + 8, 1);
    let size = fields_at(1) + 12;
    assert_eq!(Vocabulary::<8>::read(&bytes[..size]).err(), INVALID);
}
