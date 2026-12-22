use vio_loop::descriptor::{hamming_distance, BriefDescriptor};

fn descriptor(bits: u8) -> BriefDescriptor {
    BriefDescriptor { bytes: [bits] }
}

#[test]
fn agrees_with_independent_bit_comparison() {
    let query = descriptor(0b1011_0010);
    for bits in u8::MIN..=u8::MAX {
        let expected = (0..8)
            .filter(|&bit| (query.bytes[0] >> bit) & 1 != (bits >> bit) & 1)
            .count() as u32;
        assert_eq!(hamming_distance(&query, &descriptor(bits)), expected);
    }
}
