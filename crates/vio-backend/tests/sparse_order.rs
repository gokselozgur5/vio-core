use vio_backend::{elim_adjacency::ElimAdjacency, DepthNormalBlock, NormalEquations};

fn block(coupling: [f64; 3]) -> DepthNormalBlock<3> {
    DepthNormalBlock {
        diagonal: 2.0,
        gradient: 1.0,
        coupling,
    }
}

#[test]
fn pattern_matches_direct_elimination_of_a_partial_scene() {
    let blocks = [block([1.0, -2.0, 0.0]), block([0.0, 0.0, 3.0])];
    let adjacency = ElimAdjacency::<3, 2>::build(&blocks).unwrap();
    let pose = NormalEquations::<3>::default();
    let reduced = pose.eliminate_depths(&blocks).unwrap();
    for (i, row) in reduced.hessian.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            let expected = (i == 2) == (j == 2);
            assert_eq!(adjacency.populated(i, j), expected, "({i}, {j})");
            assert_eq!(value != 0.0, expected, "({i}, {j})");
        }
    }
    assert!(!adjacency.populated(3, 0) && !adjacency.populated(0, 3));
}

#[test]
fn only_a_support_change_invalidates_the_adjacency() {
    let a = block([1.0, -2.0, 0.0]);
    let b = block([0.0, 0.0, 3.0]);
    let adjacency = ElimAdjacency::<3, 2>::build(&[a, b]).unwrap();
    let mut scaled = a;
    scaled.diagonal *= 2.0;
    scaled.gradient *= 2.0;
    scaled.coupling = a.coupling.map(|v| v * 2.0);
    assert!(adjacency.is_current(&[scaled, b]));
    assert!(!adjacency.is_current(&[a, block([0.0, 3.0, 0.0])]));
    assert!(!adjacency.is_current(&[block([1.0, 0.0, 0.0]), b]));
    let mut unobserved = b;
    unobserved.diagonal = 0.0;
    assert!(!adjacency.is_current(&[a, unobserved]));
    assert!(!adjacency.is_current(&[a]));
    assert!(!adjacency.is_current(&[a, b, b]));
}

#[test]
fn rejects_excess_landmarks_and_invalid_blocks() {
    use vio_math::VioError::{InvalidParameter, NonFiniteInput};

    let valid = block([1.0, 0.0, 0.0]);
    let excess = ElimAdjacency::<3, 1>::build(&[valid, valid]);
    assert_eq!(excess, Err(InvalidParameter));
    let invalid = ElimAdjacency::<3, 1>::build(&[block([f64::NAN, 0.0, 0.0])]);
    assert_eq!(invalid, Err(NonFiniteInput));
}
