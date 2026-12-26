use vio_loop::retrieve::{rank, Candidate, Keyframe};
use vio_math::VioError;

const K0: Keyframe = keyframe(0, &[4.0, 0.0, 0.0, 0.0]);
const K1: Keyframe = keyframe(1, &[0.0, 4.0, 0.0, 0.0]);
const K2: Keyframe = keyframe(2, &[0.0, 0.0, 4.0, 0.0]);
const QUERY: [f32; 4] = [4.0, 0.0, 0.0, 0.0];
const NONE: Candidate = Candidate {
    frame: 0,
    score: 0.0,
};

const fn keyframe(frame: u64, histogram: &'static [f32]) -> Keyframe<'static> {
    Keyframe { frame, histogram }
}

fn frames(query: &[f32], keyframes: &[Keyframe]) -> Vec<u64> {
    let mut out = [NONE; 8];
    let len = rank(10, query, keyframes, 2, &mut out).unwrap();
    assert!(out[..len].iter().all(|c| c.score.is_finite()));
    out[..len].iter().map(|c| c.frame).collect()
}

#[test]
fn ranks_the_previous_view_ahead_of_unrelated_ones() {
    let mut out = [NONE; 3];
    assert_eq!(rank(10, &QUERY, &[K2, K1, K0], 2, &mut out), Ok(3));
    assert_eq!(out.map(|c| c.frame), [0, 1, 2]);
    assert_eq!(out.map(|c| c.score), [1.0, 0.0, 0.0]);

    let mut best = [NONE; 1];
    assert_eq!(rank(10, &QUERY, &[K2, K1, K0], 2, &mut best), Ok(1));
    assert_eq!(best[0].frame, 0);
    assert_eq!(rank(10, &QUERY, &[K0], 2, &mut []), Ok(0));
}

#[test]
fn excludes_local_neighbors() {
    for near in [8, 9, 10, 11, 12] {
        let k = keyframe(near, &QUERY);
        assert_eq!(frames(&QUERY, &[K0, K1, K2, k]), [0, 1, 2]);
    }
    for far in [7, 13] {
        let k = keyframe(far, &QUERY);
        assert_eq!(frames(&QUERY, &[K1, k, K0]), [0, far, 1]);
    }
}

#[test]
fn empty_histograms_score_zero() {
    let empty = keyframe(3, &[0.0; 4]);
    let mut out = [NONE; 2];
    assert_eq!(rank(10, &QUERY, &[empty, K0], 2, &mut out), Ok(2));
    assert_eq!(out.map(|c| (c.frame, c.score)), [(0, 1.0), (3, 0.0)]);
    assert_eq!(frames(&[0.0; 4], &[empty, K2, K1, K0]), [0, 1, 2, 3]);
}

#[test]
fn rejects_invalid_histograms() {
    let error = |query: &[f32], stored: &'static [f32]| {
        rank(10, query, &[keyframe(0, stored)], 2, &mut [NONE; 1]).err()
    };
    let invalid = Some(VioError::InvalidParameter);
    let non_finite = Some(VioError::NonFiniteInput);
    assert_eq!(error(&QUERY, &[1.0; 3]), invalid);
    assert_eq!(error(&QUERY, &[1.0; 5]), invalid);
    assert_eq!(error(&QUERY, &[-1.0, 2.0, 0.0, 0.0]), invalid);
    assert_eq!(error(&QUERY, &[f32::MAX; 4]), invalid);
    assert_eq!(error(&[f32::NAN; 4], &[1.0; 4]), non_finite);
    assert_eq!(error(&QUERY, &[f32::INFINITY, 0.0, 0.0, 0.0]), non_finite);
}
