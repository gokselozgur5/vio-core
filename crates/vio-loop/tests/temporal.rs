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

#[test]
fn zero_required_and_a_decreasing_query_are_invalid() {
    let invalid = VioError::InvalidParameter;
    assert_eq!(TemporalGate::new(0, 2, 1).err(), Some(invalid));
    let candidate = Some(Candidate {
        frame: 100,
        score: 0.5,
    });
    let mut gate = TemporalGate::new(2, 2, 1).unwrap();
    assert_eq!(gate.observe(10, candidate), Ok(None));
    assert_eq!(gate.observe(9, candidate), Err(invalid));
    assert_eq!(gate.observe(11, None), Ok(None));
    assert_eq!(gate.observe(12, candidate), Ok(Some(100)));
}

#[test]
fn a_repeated_query_is_invalid_and_leaves_the_evidence_unchanged() {
    let invalid = VioError::InvalidParameter;
    let mut gate = TemporalGate::new(3, 2, 1).unwrap();
    let mut observe = |query, frame| {
        let candidate = Candidate { frame, score: 0.5 };
        gate.observe(query, Some(candidate))
    };
    assert_eq!(observe(10, 100), Ok(None));
    assert_eq!(observe(10, 101), Err(invalid));
    assert_eq!(observe(10, 102), Err(invalid));
    assert_eq!(observe(11, 101), Ok(None));
    assert_eq!(observe(12, 102), Ok(Some(102)));
}

#[test]
fn a_first_query_of_zero_is_valid_but_cannot_be_repeated() {
    let candidate = Some(Candidate {
        frame: 7,
        score: 0.5,
    });
    let mut gate = TemporalGate::new(1, 2, 1).unwrap();
    assert_eq!(gate.observe(0, candidate), Ok(Some(7)));
    assert_eq!(gate.observe(0, candidate), Err(VioError::InvalidParameter));
}

#[test]
fn a_persistent_candidate_survives_one_unrelated_candidate() {
    let out = run([
        (10, 100, 0.5),
        (11, 500, 0.5),
        (12, 101, 0.5),
        (14, 102, 0.5),
    ]);
    assert_eq!(out, [None, None, None, Some(102)]);
}
