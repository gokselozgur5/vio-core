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
