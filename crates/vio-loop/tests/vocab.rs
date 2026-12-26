use vio_loop::vocab::{TrainError, Vocabulary};
use vio_math::VioError;

const FAMILIES: [&[u8]; 6] = [&[0x00], &[0x01], &[0x02], &[0xFF], &[0xFE], &[0xFD]];

#[test]
fn rejects_invalid_lengths_and_parameters() {
    let vocabulary = Vocabulary::<3>::train(&FAMILIES, 2, 1).unwrap();
    assert_eq!(vocabulary.query(&[0, 0]), Err(VioError::InvalidParameter));
    assert_eq!(vocabulary.query(&[]), Err(VioError::InvalidParameter));

    let invalid = Some(TrainError::Invalid(VioError::InvalidParameter));
    let long: [&[u8]; 2] = [&[0], &[0, 0]];
    assert_eq!(Vocabulary::<3>::train(&long, 2, 1).err(), invalid);
    assert_eq!(Vocabulary::<3>::train(&[], 2, 1).err(), invalid);
    assert_eq!(Vocabulary::<3>::train(&FAMILIES, 1, 1).err(), invalid);
    assert_eq!(Vocabulary::<3>::train(&FAMILIES, 2, 0).err(), invalid);
}

#[test]
fn stays_within_node_capacity() {
    let full = Some(TrainError::CapacityExceeded);
    assert_eq!(Vocabulary::<0>::train(&FAMILIES, 2, 1).err(), full);
    assert_eq!(Vocabulary::<2>::train(&FAMILIES, 2, 1).err(), full);
    assert!(Vocabulary::<3>::train(&FAMILIES, 2, 1).is_ok());
}

#[test]
fn branches_no_wider_than_the_distinct_words() {
    let words: [&[u8]; 3] = [&[0x00], &[0x00], &[0xFF]];
    let vocabulary = Vocabulary::<3>::train(&words, 3, 4).unwrap();
    assert_eq!(vocabulary.query(&[0x00]), Ok(0));
    assert_eq!(vocabulary.query(&[0xFF]), Ok(1));
}

#[test]
fn separates_two_families_with_stable_leaf_numbers() {
    let build = || Vocabulary::<3>::train(&FAMILIES, 2, 1).unwrap();
    for vocabulary in [build(), build()] {
        for (word, leaf) in FAMILIES.iter().zip([0, 0, 0, 1, 1, 1]) {
            assert_eq!(vocabulary.query(word), Ok(leaf));
        }
        assert_eq!(vocabulary.query(&[0x03]), Ok(0));
        assert_eq!(vocabulary.query(&[0xFC]), Ok(1));
    }
}

#[test]
fn clears_a_centre_bit_on_a_tied_vote() {
    let words: [&[u8]; 3] = [&[0x00], &[0xFF], &[0x03]];
    let vocabulary = Vocabulary::<3>::train(&words, 2, 1).unwrap();
    // Equidistant from 0x00 and 0xFF, but not from 0x03 and 0xFF.
    assert_eq!(vocabulary.query(&[0x3C]), Ok(0));
}

#[test]
fn keeps_the_centre_of_an_emptied_cluster() {
    let words: [&[u8]; 5] = [&[14], &[8], &[9], &[4], &[5]];
    let vocabulary = Vocabulary::<4>::train(&words, 3, 1).unwrap();
    for (word, leaf) in words.iter().zip([0, 1, 1, 0, 0]) {
        assert_eq!(vocabulary.query(word), Ok(leaf));
    }
    // The third cluster loses every word and keeps its last centre, 0x01.
    assert_eq!(vocabulary.query(&[1]), Ok(2));
}
