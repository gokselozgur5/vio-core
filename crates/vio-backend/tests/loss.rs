use vio_backend::{NormalEquations, RobustLoss};

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
}

#[test]
fn huber_cost_and_gradient_across_threshold() {
    let loss = RobustLoss::Huber { scale: 2.0 };
    for (norm, cost, slope) in [(1.0, 0.5, 1.0), (2.0, 2.0, 2.0), (3.0, 4.0, 2.0)] {
        let mut normal = NormalEquations::default();
        normal.add_block(loss, &[-norm], &[[2.0]]).unwrap();
        close(normal.cost, cost);
        close(normal.gradient[0], -2.0 * slope);
        close(normal.hessian[0][0], 4.0 * slope / norm);
    }
}

#[test]
fn cauchy_at_scale_uses_one_weight_for_the_entire_block() {
    let loss = RobustLoss::Cauchy { scale: 5.0 };
    let mut normal = NormalEquations::default();
    normal
        .add_block(loss, &[3.0, 4.0], &[[2.0, 1.0], [1.0, -1.0]])
        .unwrap();
    close(normal.cost, 12.5 * core::f64::consts::LN_2);
    close(normal.gradient[0], 5.0);
    close(normal.gradient[1], -0.5);
    close(normal.hessian[0][0], 2.5);
    close(normal.hessian[0][1], 0.5);
    close(normal.hessian[1][0], 0.5);
    close(normal.hessian[1][1], 1.0);
}

#[test]
fn gradient_matches_an_independent_cost_derivative() {
    let huber = |r: f64| {
        if r.abs() <= 2.0 {
            0.5 * r * r
        } else {
            2.0 * (r.abs() - 1.0)
        }
    };
    let cauchy = |r: f64| 2.0 * (r * r / 4.0).ln_1p();
    type ReferenceCost = fn(f64) -> f64;
    let cases: [(RobustLoss, ReferenceCost); 2] = [
        (RobustLoss::Huber { scale: 2.0 }, huber),
        (RobustLoss::Cauchy { scale: 2.0 }, cauchy),
    ];
    for (loss, reference) in cases {
        for r in [-4.0, -1.0, 0.0, 1.0, 4.0] {
            let step = 1e-5;
            let derivative = (reference(r + step) - reference(r - step)) / (2.0 * step);
            let mut normal = NormalEquations::default();
            normal.add_block(loss, &[r], &[[1.0]]).unwrap();
            assert!((normal.gradient[0] - derivative).abs() < 1e-9);
        }
    }
}

#[test]
fn zero_and_extreme_magnitudes_keep_the_expected_scaling() {
    for loss in [
        RobustLoss::Huber { scale: 1.0 },
        RobustLoss::Cauchy { scale: 1.0 },
    ] {
        let mut normal = NormalEquations::default();
        normal.add_block(loss, &[0.0], &[[2.0]]).unwrap();
        assert_eq!(normal.cost, 0.0);
        assert_eq!(normal.gradient, [0.0]);
        assert_eq!(normal.hessian, [[4.0]]);
        close(loss.cost(1e-150).unwrap() / 5e-301, 1.0);
    }
    let huber = RobustLoss::Huber { scale: 1e-200 };
    close(huber.cost(1e200).unwrap(), 1.0);
    let cauchy = RobustLoss::Cauchy { scale: 1.0 };
    close(cauchy.cost(1e200).unwrap(), 1e200_f64.ln());
    let mut normal = NormalEquations::default();
    normal.add_block(cauchy, &[1e200], &[[1e200]]).unwrap();
    close(normal.gradient[0], 1.0);
    close(normal.hessian[0][0], 1.0);
}

#[test]
fn invalid_blocks_leave_accumulated_equations_intact() {
    use vio_math::VioError::{InvalidParameter, NonFiniteInput};

    let valid = RobustLoss::Huber { scale: 1.0 };
    let mut normal = NormalEquations::default();
    normal.add_block(valid, &[1.0], &[[2.0]]).unwrap();
    let before = normal.clone();
    let scale_cases = [
        (0.0, InvalidParameter),
        (-0.0, InvalidParameter),
        (-1.0, InvalidParameter),
        (f64::NAN, NonFiniteInput),
        (f64::INFINITY, NonFiniteInput),
        (f64::NEG_INFINITY, NonFiniteInput),
    ];
    for (scale, error) in scale_cases {
        for loss in [RobustLoss::Huber { scale }, RobustLoss::Cauchy { scale }] {
            assert_eq!(normal.add_block(loss, &[0.0], &[[1.0]]), Err(error));
            assert_eq!(normal, before);
        }
    }
    for (loss, r, j) in [
        (valid, f64::NAN, 1.0),
        (valid, 1.0, f64::INFINITY),
        (valid, 1.0, f64::MAX),
        (RobustLoss::Huber { scale: f64::MAX }, f64::MAX, 1.0),
        (RobustLoss::Cauchy { scale: f64::MAX }, f64::MAX, 1.0),
    ] {
        assert_eq!(normal.add_block(loss, &[r], &[[j]]), Err(NonFiniteInput));
        assert_eq!(normal, before);
    }
    assert_eq!(valid.cost(-1.0), Err(InvalidParameter));
}
