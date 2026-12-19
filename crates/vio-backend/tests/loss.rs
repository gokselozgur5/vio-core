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
