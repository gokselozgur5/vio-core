use vio_loop::incremental::Index;
use vio_loop::retrieve::{rank, Candidate, Keyframe};
use vio_math::VioError;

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

#[test]
fn an_evicted_keyframe_is_not_proposed_through_its_old_slot() {
    let query = [0.0, 0.0, 0.0, 1.0];
    let mut index = Index::<4, 1>::new();
    index.insert(10, &query).unwrap();
    index.remove(10).unwrap();
    index.insert(20, &[1.0, 0.0, 0.0, 0.0]).unwrap();
    let mut out = [NONE; 4];
    assert_eq!(index.rank(1000, &query, 0, &mut out), Ok(1));
    let (frame, score) = (20, 0.0);
    assert_eq!(out[0], Candidate { frame, score });
}

#[test]
fn a_refused_call_leaves_the_index_unchanged() {
    let one = [1.0, 0.0];
    let mut index = Index::<2, 2>::new();
    index.insert(1, &one).unwrap();
    let invalid = Err(VioError::InvalidParameter);
    assert_eq!(index.insert(1, &[0.0, 1.0]), invalid);
    assert_eq!(index.insert(2, &[1.0]), invalid);
    assert_eq!(index.insert(2, &[-1.0, 0.0]), invalid);
    let not_finite = Err(VioError::NonFiniteInput);
    assert_eq!(index.insert(2, &[f32::NAN, 0.0]), not_finite);
    assert_eq!(index.remove(2), invalid);
    let mut out = [NONE; 3];
    assert_eq!(index.rank(9, &one, 0, &mut out), Ok(1));
    index.insert(2, &one).unwrap();
    assert_eq!(index.insert(3, &one), invalid);
    assert_eq!(index.rank(9, &one, 0, &mut out), Ok(2));
    assert_eq!(out.map(|c| c.frame), [1, 2, u64::MAX]);
    assert_eq!(out.map(|c| c.score), [1.0, 1.0, -1.0]);
}

#[test]
fn a_query_does_not_copy_the_histograms_onto_the_stack() {
    let mut index = Box::new(Index::<4096, 16>::new());
    let query = vec![1.0; 4096];
    index.insert(10, &query).unwrap();
    std::thread::scope(|scope| {
        let small = std::thread::Builder::new().stack_size(128 * 1024);
        let ranked = small.spawn_scoped(scope, || index.rank(1000, &query, 0, &mut [NONE]));
        assert_eq!(ranked.unwrap().join().unwrap(), Ok(1));
    });
}

/// Ranks through the index and through a full rebuild of `live`, and requires
/// the same result and the same candidates.
fn assert_rebuild<const W: usize, const S: usize>(
    index: &Index<W, S>,
    live: &[(u64, [f32; W])],
    query_frame: u64,
    query: &[f32],
    exclusion: u64,
    len: usize,
) -> Result<usize, VioError> {
    let keyframes: Vec<_> = live
        .iter()
        .map(|(frame, histogram)| Keyframe {
            frame: *frame,
            histogram,
        })
        .collect();
    let (mut got, mut full) = (vec![NONE; len], vec![NONE; len]);
    let ranked = index.rank(query_frame, query, exclusion, &mut got);
    let rebuilt = rank(query_frame, query, &keyframes, exclusion, &mut full);
    assert_eq!(ranked, rebuilt);
    if ranked.is_ok() {
        assert_eq!(got, full);
    }
    ranked
}

fn filled<const W: usize, const S: usize>(live: &[(u64, [f32; W])]) -> Index<W, S> {
    let mut index = Index::new();
    for (frame, histogram) in live {
        index.insert(*frame, histogram).unwrap();
    }
    index
}

#[test]
fn disjoint_and_reordered_histograms_score_as_a_rebuild_does() {
    let live = [(10, [0.0, 0.0, 0.3])];
    let index = filled::<3, 2>(&live);
    let ranked = assert_rebuild(&index, &live, 100, &[0.1, 0.7, 0.0], 0, 2);
    assert_eq!(ranked, Ok(1));
    let live = [(10, [0.1, 0.2, 0.3]), (11, [0.3, 0.2, 0.1])];
    let index = filled::<3, 2>(&live);
    let ranked = assert_rebuild(&index, &live, 100, &[0.2, 0.3, 0.1], 0, 2);
    assert_eq!(ranked, Ok(2));
}

#[test]
fn a_query_length_is_checked_only_against_a_live_keyframe() {
    let empty = Index::<3, 2>::new();
    assert_eq!(assert_rebuild(&empty, &[], 100, &[1.0, 1.0], 0, 2), Ok(0));
    let live = [(10, [1.0, 0.0, 0.0])];
    let index = filled::<3, 2>(&live);
    let ranked = assert_rebuild(&index, &live, 100, &[1.0, 1.0], 0, 2);
    assert_eq!(ranked, Err(VioError::InvalidParameter));
}

#[test]
fn an_empty_histogram_on_either_side_is_still_ranked() {
    let live = [(10, [0.0; 3]), (11, [0.5, 0.0, 0.0])];
    let index = filled::<3, 2>(&live);
    for query in [[0.0; 3], [0.5, 0.0, 0.0]] {
        assert_eq!(assert_rebuild(&index, &live, 100, &query, 0, 2), Ok(2));
    }
}
