//! Byte round trip and rejection of damaged vocabulary files.

use vio_loop::descriptor::DESCRIPTOR_BYTES;
use vio_loop::vocab::Vocabulary;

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
