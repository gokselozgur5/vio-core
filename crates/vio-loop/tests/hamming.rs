use vio_loop::descriptor::{hamming_distance, nearest_descriptor, BriefDescriptor};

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

#[test]
fn selects_only_the_unique_closest_candidate() {
    let query = descriptor(0);
    let mut candidates = [descriptor(3), descriptor(12), descriptor(1), descriptor(7)];
    assert_eq!(nearest_descriptor(&query, &candidates), Some((2, 1)));
    candidates.reverse();
    assert_eq!(nearest_descriptor(&query, &candidates), Some((1, 1)));
    assert_eq!(nearest_descriptor(&query, &candidates[2..]), None);
    assert_eq!(nearest_descriptor(&query, &[query, query]), None);
    assert_eq!(nearest_descriptor(&query, &[query]), Some((0, 0)));
    assert_eq!(nearest_descriptor(&query, &[]), None);
}
