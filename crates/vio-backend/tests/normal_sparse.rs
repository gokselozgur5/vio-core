use vio_backend::{NormalEquations, RobustLoss};

#[test]
fn columns_place_the_block() {
    let loss = RobustLoss::Huber { scale: 10.0 };
    let mut sparse = NormalEquations::<3>::default();
    sparse
        .add_block_at(loss, &[2.0], &[2, 0], &[[3.0, 5.0]])
        .unwrap();
    assert_eq!(sparse.cost, 2.0);
    assert_eq!(sparse.gradient, [10.0, 0.0, 6.0]);
    assert_eq!(
        sparse.hessian,
        [[25.0, 0.0, 15.0], [0.0; 3], [15.0, 0.0, 9.0]]
    );
    let mut dense = NormalEquations::<3>::default();
    dense.add_block(loss, &[2.0], &[[5.0, 0.0, 3.0]]).unwrap();
    assert_eq!(sparse, dense);
}
