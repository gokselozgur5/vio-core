use vio_frontend::stereo_pairs::{Decision, DiscardReason, Side, StereoPairer};

fn pair(left: usize, right: usize) -> Decision {
    Decision::Pair { left, right }
}

fn discard(side: Side, index: usize, reason: DiscardReason) -> Decision {
    Decision::Discard {
        side,
        index,
        reason,
    }
}

#[test]
fn dropped_and_repeated_right_images_are_discarded_with_reasons() {
    let mut pairer = StereoPairer::new(&[0, 10, 20], &[1, 1, 21], 2).unwrap();
    let expected = [
        pair(0, 0),
        discard(Side::Right, 1, DiscardReason::RepeatedTimestamp),
        discard(Side::Left, 1, DiscardReason::NoUnusedPartnerWithinBound),
        pair(2, 2),
    ];
    for decision in expected {
        assert_eq!(pairer.next(), Some(decision));
    }
    assert_eq!(pairer.next(), None);
}
