use vio_loop::descriptor::{hamming_distance, nearest_descriptor, BriefDescriptor};

fn descriptor(bits: u8) -> BriefDescriptor {
    BriefDescriptor { bytes: [bits] }
}

fn reference_distance(query: BriefDescriptor, candidate: BriefDescriptor) -> u32 {
    (0..8)
        .filter(|&bit| (query.bytes[0] >> bit) & 1 != (candidate.bytes[0] >> bit) & 1)
        .count() as u32
}

#[test]
fn agrees_with_independent_bit_comparison() {
    let query = descriptor(0b1011_0010);
    for bits in u8::MIN..=u8::MAX {
        let candidate = descriptor(bits);
        assert_eq!(
            hamming_distance(&query, &candidate),
            reference_distance(query, candidate)
        );
    }
}

#[test]
fn selects_only_the_unique_closest_candidate() {
    let query = descriptor(0b1011_0010);
    let mut candidates = [3, 12, 1, 7].map(|bits| descriptor(query.bytes[0] ^ bits));
    for _ in 0..2 {
        let mut ranking = candidates.map(|candidate| reference_distance(query, candidate));
        ranking.sort();
        assert!(ranking[0] < ranking[1]);
        let best = candidates
            .iter()
            .position(|&candidate| reference_distance(query, candidate) == ranking[0])
            .unwrap();
        assert_eq!(
            nearest_descriptor(&query, &candidates),
            Some((best, ranking[0]))
        );
        candidates.reverse();
    }
    assert_eq!(nearest_descriptor(&query, &candidates[..2]), None);
    assert_eq!(nearest_descriptor(&query, &[query, query]), None);
    assert_eq!(nearest_descriptor(&query, &[query]), Some((0, 0)));
    assert_eq!(nearest_descriptor(&query, &[]), None);
}
