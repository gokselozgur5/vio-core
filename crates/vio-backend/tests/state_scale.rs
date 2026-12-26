use vio_backend::NormalEquations;

// `NormalEquations` solves `H x = -g`, so a right-hand side `b` is `g = -b`.
fn equations<const N: usize>(hessian: [[f64; N]; N], rhs: [f64; N]) -> NormalEquations<N> {
    NormalEquations {
        cost: 0.0,
        gradient: rhs.map(|value| -value),
        hessian,
    }
}

#[test]
fn scaled_solve_returns_the_step_in_original_units() {
    let system = equations([[2.0, 1.0], [1.0, 3.0]], [1.0, 2.0]);
    let step = system.scaled_step(&[1.0, 1000.0]).unwrap();
    for (actual, expected) in step.into_iter().zip([0.2, 0.6]) {
        assert!((actual - expected).abs() < 1e-12, "{step:?}");
    }
}
