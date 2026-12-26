use vio_frontend::stereo_pairs::{Decision, DiscardReason, Side, StereoPairError, StereoPairer};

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

#[test]
fn skew_bound_is_inclusive() {
    for (left, right) in [(0, 2), (2, 0)] {
        let (left, right) = ([left], [right]);
        let mut pairer = StereoPairer::new(&left, &right, 2).unwrap();
        assert_eq!(pairer.next(), Some(pair(0, 0)));
        assert_eq!(pairer.next(), None);
    }
    let decisions = StereoPairer::new(&[0], &[3], 2).unwrap();
    assert!(decisions.eq([
        discard(Side::Left, 0, DiscardReason::NoUnusedPartnerWithinBound),
        discard(Side::Right, 0, DiscardReason::NoUnusedPartnerWithinBound),
    ]));
}

#[test]
fn leftovers_keep_their_own_reason() {
    let decisions = StereoPairer::new(&[5, 5, 9], &[], 2).unwrap();
    assert!(decisions.eq([
        discard(Side::Left, 0, DiscardReason::NoUnusedPartnerWithinBound),
        discard(Side::Left, 1, DiscardReason::RepeatedTimestamp),
        discard(Side::Left, 2, DiscardReason::NoUnusedPartnerWithinBound),
    ]));
}

#[test]
fn decreasing_stamps_name_the_stream_and_index() {
    let error = |side, index| StereoPairError::DecreasingTimestamp { side, index };
    let left = StereoPairer::new(&[0, 2, 1], &[0], 2).unwrap_err();
    assert_eq!(left, error(Side::Left, 2));
    let right = StereoPairer::new(&[0], &[4, 3], 2).unwrap_err();
    assert_eq!(right, error(Side::Right, 1));
}

#[test]
fn bound_below_half_a_period_does_not_shift_pairs_after_a_drop() {
    // The right image near left 0 is missing, so bound 9 would pair one frame late.
    let decisions = StereoPairer::new(&[0, 10, 20], &[9, 19], 2).unwrap();
    assert!(decisions.eq([
        discard(Side::Left, 0, DiscardReason::NoUnusedPartnerWithinBound),
        pair(1, 0),
        pair(2, 1),
    ]));
}
