use vio_loop::descriptor::{reciprocal_matches, BriefDescriptor};

fn descriptor(bits: u8) -> BriefDescriptor {
    BriefDescriptor { bytes: [bits] }
}

#[test]
fn keeps_only_the_unique_symmetric_match() {
    let left = [0, 255].map(descriptor);
    let right = [1, 2, 255].map(descriptor);

    assert_eq!(
        reciprocal_matches(&left, &right, 0.75).collect::<Vec<_>>(),
        [(1, 2)]
    );
    assert_eq!(
        reciprocal_matches(&right, &left, 0.75).collect::<Vec<_>>(),
        [(2, 1)]
    );
}

#[test]
fn applies_the_strict_ratio_in_both_directions() {
    let left = [0, 7].map(descriptor);
    let right = [1, 240].map(descriptor);

    // For 0 ↔ 1 the forward ratio is 1/4 and the reverse ratio is 1/2.
    assert_eq!(reciprocal_matches(&left, &right, 0.5).next(), None);
    assert_eq!(
        reciprocal_matches(&left, &right, 0.75).collect::<Vec<_>>(),
        [(0, 0)]
    );
}

#[test]
fn rejects_zero_distance_ties_and_requires_a_runner_up() {
    let left = [0, 255].map(descriptor);
    let right = [0, 0, 255].map(descriptor);

    assert_eq!(
        reciprocal_matches(&left, &right, 0.75).collect::<Vec<_>>(),
        [(1, 2)]
    );
    assert_eq!(reciprocal_matches(&left[..1], &left, 0.75).next(), None);
    assert_eq!(reciprocal_matches(&left, &[], 0.75).next(), None);
    for ratio in [0.0, -1.0, 1.01, f64::INFINITY, f64::NAN] {
        assert_eq!(reciprocal_matches(&left, &left, ratio).next(), None);
    }
}

#[test]
fn drops_the_second_claim_on_a_shared_neighbor() {
    // Both left features prefer right 0, which prefers left 0.
    let left = [0, 7].map(descriptor);
    let right = [1, 255].map(descriptor);

    assert_eq!(
        reciprocal_matches(&left, &right, 0.75).collect::<Vec<_>>(),
        [(0, 0)]
    );
}
