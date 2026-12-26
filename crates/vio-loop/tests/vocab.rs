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
