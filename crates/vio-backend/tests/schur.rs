use vio_backend::{DepthNormalBlock, NormalEquations};
use vio_math::{Cholesky, Matrix};

fn solve<const N: usize>(hessian: [[f64; N]; N], gradient: [f64; N]) -> [f64; N] {
    Cholesky::factor(&Matrix::from_rows(hessian), 0.0)
        .unwrap()
        .solve(&Matrix::from_rows(gradient.map(|entry| [-entry])))
        .unwrap()
        .into_rows()
        .map(|[entry]| entry)
}

#[test]
fn reduced_and_recovered_increments_match_full_dense_solve() {
    let pose = NormalEquations {
        cost: 7.0,
        gradient: [1.0, -2.0],
        hessian: [[8.0, 0.5], [0.5, 6.0]],
    };
    let depths = [
        DepthNormalBlock {
            diagonal: 4.0,
            gradient: 3.0,
            coupling: [1.0, -2.0],
        },
        DepthNormalBlock {
            diagonal: 9.0,
            gradient: -1.0,
            coupling: [-3.0, 1.5],
        },
    ];
    let expected = solve(
        [
            [8.0, 0.5, 1.0, -3.0],
            [0.5, 6.0, -2.0, 1.5],
            [1.0, -2.0, 4.0, 0.0],
            [-3.0, 1.5, 0.0, 9.0],
        ],
        [1.0, -2.0, 3.0, -1.0],
    );
    let reduced = pose.eliminate_depths(&depths).unwrap();
    assert_eq!(reduced.cost, pose.cost);
    assert_eq!(reduced.hessian[0][1], 1.5);
    assert_eq!(reduced.hessian[1][0], 1.5);
    let [x, y] = solve(reduced.hessian, reduced.gradient);
    let recovered = depths.map(|depth| depth.recover(&[x, y]).unwrap());
    for (actual, expected) in [x, y, recovered[0], recovered[1]].into_iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-12);
    }
}

#[test]
fn recovery_preserves_a_subnormal_depth_row() {
    let smallest = f64::from_bits(1);
    let depth = DepthNormalBlock {
        diagonal: smallest,
        gradient: 0.0,
        coupling: [smallest],
    };
    assert_eq!(depth.recover(&[0.5]), Ok(-0.5));
}
