use vio_loop::incremental::Index;
use vio_loop::retrieve::{rank, Candidate, Keyframe};

const NONE: Candidate = Candidate {
    frame: u64::MAX,
    score: -1.0,
};

#[test]
fn matches_a_full_rebuild_of_the_live_keyframes() {
    let (a, b) = ([1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0]);
    let (c, d) = ([0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]);
    let mut index = Index::<4, 4>::new();
    for (frame, histogram) in [(10, &a), (20, &b), (30, &c)] {
        index.insert(frame, histogram).unwrap();
    }
    index.remove(20).unwrap();
    index.insert(40, &d).unwrap();
    let live = [(10, &a), (30, &c), (40, &d)];
    let live = live.map(|(frame, histogram)| Keyframe { frame, histogram });
    let (mut got, mut full) = ([NONE; 4], [NONE; 4]);
    assert_eq!(index.rank(1000, &a, 0, &mut got), Ok(3));
    assert_eq!(rank(1000, &a, &live, 0, &mut full), Ok(3));
    assert_eq!(got, full);
    assert_eq!(got.map(|c| c.frame), [10, 40, 30, u64::MAX]);
    assert_eq!(got.map(|c| c.score), [1.0, 0.5, 0.0, -1.0]);
}
