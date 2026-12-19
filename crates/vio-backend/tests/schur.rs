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

#[test]
fn disconnected_depths_leave_pose_equations_intact() {
    let pose = NormalEquations {
        cost: 2.0,
        gradient: [3.0, -5.0],
        hessian: [[7.0, -1.0], [-1.0, 6.0]],
    };
    let depths = [
        DepthNormalBlock {
            diagonal: 0.0,
            gradient: 0.0,
            coupling: [0.0; 2],
        },
        DepthNormalBlock {
            diagonal: 4.0,
            gradient: 8.0,
            coupling: [0.0; 2],
        },
    ];
    assert_eq!(pose.eliminate_depths(&depths).unwrap(), pose);
    assert_eq!(
        depths.map(|depth| depth.recover(&[3.0, 4.0])),
        [Ok(0.0), Ok(-2.0)]
    );
}

#[test]
fn small_positive_pivot_retains_information_and_supports_repeated_recovery() {
    let pose = NormalEquations {
        cost: 0.0,
        gradient: [5.0],
        hessian: [[3.0]],
    };
    let depth = DepthNormalBlock {
        diagonal: 1e-300,
        gradient: -2e-150,
        coupling: [1e-150],
    };
    let reduced = pose.eliminate_depths(&[depth]).unwrap();
    assert!((reduced.hessian[0][0] - 2.0).abs() < 1e-12);
    assert!((reduced.gradient[0] - 7.0).abs() < 1e-12);
    let mut recovered = [0.0; 3];
    for (increment, pose_delta) in recovered.iter_mut().zip([1.0, 2.0, 3.0]) {
        *increment = depth.recover(&[pose_delta]).unwrap();
    }
    for (increment, expected) in recovered.into_iter().zip([1.0, 0.0, -1.0]) {
        assert!((increment * 1e-150 - expected).abs() < 1e-12);
    }
}

#[test]
fn invalid_depth_rows_return_typed_errors() {
    use vio_math::VioError::{InvalidParameter, NonFiniteInput, SingularMatrix};

    let pose = NormalEquations::<1>::default();
    let cases = [
        (0.0, 1.0, 0.0, SingularMatrix),
        (0.0, 0.0, 1.0, SingularMatrix),
        (-1.0, 0.0, 0.0, InvalidParameter),
        (f64::NAN, 0.0, 0.0, NonFiniteInput),
        (1.0, f64::INFINITY, 0.0, NonFiniteInput),
        (1.0, 0.0, f64::NAN, NonFiniteInput),
    ];
    for (diagonal, gradient, coupling, error) in cases {
        let depth = DepthNormalBlock {
            diagonal,
            gradient,
            coupling: [coupling],
        };
        assert_eq!(pose.eliminate_depths(&[depth]), Err(error));
        assert_eq!(depth.recover(&[0.0]), Err(error));
    }
}

#[test]
fn rejects_nonfinite_pose_values_and_overflow() {
    use vio_math::VioError::NonFiniteInput;

    let mut pose = NormalEquations::<1>::default();
    pose.hessian[0][0] = f64::INFINITY;
    assert_eq!(pose.eliminate_depths(&[]), Err(NonFiniteInput));

    let depth = DepthNormalBlock {
        diagonal: 1.0,
        gradient: 0.0,
        coupling: [f64::MAX],
    };
    assert_eq!(
        NormalEquations::default().eliminate_depths(&[depth]),
        Err(NonFiniteInput)
    );
    assert_eq!(depth.recover(&[f64::NAN]), Err(NonFiniteInput));
    assert_eq!(depth.recover(&[2.0]), Err(NonFiniteInput));
}
