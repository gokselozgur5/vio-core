use vio_backend::NormalEquations;
use vio_math::VioError;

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

#[test]
fn zero_negative_and_nonfinite_scales_are_refused() {
    let system = equations([[2.0, 1.0], [1.0, 3.0]], [1.0, 2.0]);
    for bad in [0.0, -0.0, -1.0] {
        let refused = system.scaled_step(&[1.0, bad]);
        assert_eq!(refused, Err(VioError::InvalidParameter), "{bad}");
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let refused = system.scaled_step(&[bad, 1.0]);
        assert_eq!(refused, Err(VioError::NonFiniteInput), "{bad}");
    }
    // A singular system shows that the scale is refused before any factoring.
    let singular = equations([[0.0]], [1.0]);
    let refused = singular.scaled_step(&[-1.0]);
    assert_eq!(refused, Err(VioError::InvalidParameter));
}
