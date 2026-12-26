use vio_backend::{DensePrior, KeyframeWindow, NavigationState, NormalEquations};
use vio_math::{Se3, Vec3};

/// A prior on one retained frame with cost 5 and the given leading entries.
fn prior(gradient: [f64; 2], hessian: [[f64; 2]; 2]) -> DensePrior<15, 1> {
    let state = NavigationState {
        pose: Se3::identity(),
        velocity: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    };
    let mut window = KeyframeWindow::<2>::new();
    let evicted = window.insert(state).unwrap();
    let retained = window.insert(state).unwrap();
    let mut batch = NormalEquations::<30> {
        cost: 5.0,
        ..Default::default()
    };
    for i in 0..15 {
        batch.hessian[i][i] = 1.0;
    }
    for i in 0..2 {
        batch.gradient[15 + i] = gradient[i];
        batch.hessian[15 + i][15..17].copy_from_slice(&hessian[i]);
    }
    window
        .marginalize_frame(&[evicted, retained], evicted, &batch)
        .unwrap()
}

fn along(x: f64, y: f64) -> [f64; 15] {
    let mut delta = [0.0; 15];
    delta[..2].copy_from_slice(&[x, y]);
    delta
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
}

#[test]
fn fixture_keeps_the_retained_entries() {
    let prior = prior([3.0, 0.0], [[2.0, 0.0], [0.0, 0.0]]);
    close(prior.quadratic().cost, 5.0);
    close(prior.quadratic().gradient[0], 3.0);
    close(prior.quadratic().hessian[0][0], 2.0);
}

#[test]
fn recentering_updates_cost_and_gradient_but_not_curvature() {
    let prior = prior([3.0, 0.0], [[2.0, 0.0], [0.0, 0.0]]);
    let local = prior.recentered(&along(0.5, 0.0)).unwrap();
    close(local.cost, 6.75);
    close(local.gradient[0], 4.0);
    close(local.hessian[0][0], 2.0);
    close(local.quadratic_cost(&along(0.25, 0.0)).unwrap(), 7.8125);
}
