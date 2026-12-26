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
