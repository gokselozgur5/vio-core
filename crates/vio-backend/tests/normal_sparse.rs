use vio_backend::{NormalEquations, RobustLoss};
use vio_math::VioError;

fn noise(seed: &mut u32) -> f64 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    f64::from(*seed) / f64::from(u32::MAX) - 0.5
}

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

#[test]
fn matches_add_block_on_random_blocks() {
    let triples = [[0, 5, 11], [7, 2, 9], [3, 4, 1], [11, 0, 6]];
    let losses = [
        RobustLoss::Huber { scale: 0.3 },
        RobustLoss::Cauchy { scale: 0.3 },
    ];
    let mut seed = 42;
    let mut sparse = NormalEquations::<12>::default();
    let mut dense = NormalEquations::<12>::default();
    for block in 0..200 {
        let columns: [usize; 3] = triples[block % triples.len()];
        let loss = losses[block % losses.len()];
        let residual: [f64; 2] = core::array::from_fn(|_| noise(&mut seed));
        let jacobian: [[f64; 3]; 2] =
            core::array::from_fn(|_| core::array::from_fn(|_| noise(&mut seed)));
        let mut rows = [[0.0; 12]; 2];
        for (row, values) in rows.iter_mut().zip(jacobian) {
            for (column, value) in columns.into_iter().zip(values) {
                row[column] = value;
            }
        }
        sparse
            .add_block_at(loss, &residual, &columns, &jacobian)
            .unwrap();
        dense.add_block(loss, &residual, &rows).unwrap();
        assert_eq!(sparse, dense, "block {block}");
    }
}

#[test]
fn rejects_bad_columns_and_overflow_without_a_change() {
    let loss = RobustLoss::Huber { scale: 10.0 };
    let mut system = NormalEquations::<3>::default();
    system
        .add_block_at(loss, &[2.0], &[2, 0], &[[3.0, 5.0]])
        .unwrap();
    let before = system.clone();
    for (columns, jacobian, expected) in [
        ([1, 1], [[1.0, 1.0]], VioError::InvalidParameter),
        ([0, 3], [[1.0, 1.0]], VioError::InvalidParameter),
        ([0, 1], [[1e200, 1e200]], VioError::NonFiniteInput),
    ] {
        let result = system.add_block_at(loss, &[1.0], &columns, &jacobian);
        assert_eq!(result, Err(expected), "columns {columns:?}");
        assert_eq!(system, before, "columns {columns:?}");
    }
}

#[test]
fn rejects_a_repeat_that_is_not_adjacent() {
    let loss = RobustLoss::Huber { scale: 10.0 };
    let mut system = NormalEquations::<4>::default();
    system
        .add_block_at(loss, &[2.0], &[2, 0], &[[3.0, 5.0]])
        .unwrap();
    let before = system.clone();
    let result = system.add_block_at(loss, &[1.0], &[0, 1, 2, 1], &[[1.0, 1.0, 1.0, 1.0]]);
    assert_eq!(result, Err(VioError::InvalidParameter));
    assert_eq!(system, before);
}

#[test]
fn reports_bad_columns_before_a_non_finite_residual() {
    let loss = RobustLoss::Huber { scale: 10.0 };
    let mut system = NormalEquations::<4>::default();
    system
        .add_block_at(loss, &[2.0], &[2, 0], &[[3.0, 5.0]])
        .unwrap();
    let before = system.clone();
    let result = system.add_block_at(loss, &[f64::NAN], &[1, 1], &[[1.0, 1.0]]);
    assert_eq!(result, Err(VioError::InvalidParameter));
    assert_eq!(system, before);
}
