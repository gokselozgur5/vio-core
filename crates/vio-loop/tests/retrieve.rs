use vio_loop::retrieve::{rank, Candidate, Keyframe};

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
