use vio_loop::retrieve::Candidate;
use vio_loop::temporal::TemporalGate;
use vio_math::VioError;

/// Feeds (query, candidate, score) steps to a gate that requires 3 observations,
/// with a query gap of 2 and a candidate tolerance of 1.
fn run<const N: usize>(steps: [(u64, u64, f32); N]) -> [Option<u64>; N] {
    let mut gate = TemporalGate::new(3, 2, 1).unwrap();
    steps.map(|(query, frame, score)| {
        let candidate = Candidate { frame, score };
        gate.observe(query, Some(candidate)).unwrap()
    })
}

#[test]
fn confirms_a_persistent_candidate_across_query_gaps() {
    let out = run([(10, 100, 0.5), (12, 101, 0.5), (14, 102, 0.5)]);
    assert_eq!(out, [None, None, Some(102)]);
}

#[test]
fn an_isolated_high_score_never_confirms() {
    let out = run([(10, 100, 0.3), (11, 500, 0.99), (12, 101, 0.3)]);
    assert_eq!(out, [None, None, None]);
}

#[test]
fn a_gap_beyond_the_limit_restarts_the_count() {
    let out = run([
        (10, 100, 0.5),
        (11, 101, 0.5),
        (14, 102, 0.5),
        (15, 103, 0.5),
        (16, 104, 0.5),
    ]);
    assert_eq!(out, [None, None, None, None, Some(104)]);
}
