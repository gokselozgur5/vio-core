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

// Gaussian elimination, independent of the Cholesky factorization under test.
fn dense_solve<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> [f64; N] {
    for p in 0..N {
        for r in p + 1..N {
            let ratio = a[r][p] / a[p][p];
            let pivot_row = a[p];
            for (entry, pivot) in a[r].iter_mut().zip(pivot_row) {
                *entry -= ratio * pivot;
            }
            b[r] -= ratio * b[p];
        }
    }
    for p in (0..N).rev() {
        let known: f64 = (p + 1..N).map(|c| a[p][c] * b[c]).sum();
        b[p] = (b[p] - known) / a[p][p];
    }
    b
}

#[test]
fn scaled_velocity_and_bias_blocks_match_the_dense_solve() {
    // Coupled and diagonally dominant, hence positive definite.
    let hessian: [[f64; 15]; 15] = core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            let coupling = 1.0 / (1 + i + j) as f64;
            coupling + if i == j { 4.0 + i as f64 } else { 0.0 }
        })
    });
    let rhs = core::array::from_fn(|i| (i as f64 - 7.0) / 3.0);
    // Pose stays in its own units; velocity, gyro and accel bias are scaled.
    let scale = core::array::from_fn(|i| match i {
        0..=5 => 1.0,
        6..=8 => 10.0,
        9..=11 => 1e-3,
        _ => 1e-2,
    });
    let step = equations(hessian, rhs).scaled_step(&scale).unwrap();
    for (actual, expected) in step.into_iter().zip(dense_solve(hessian, rhs)) {
        assert!((actual - expected).abs() < 1e-12, "{actual} {expected}");
    }
}

#[test]
fn a_scale_that_underflows_the_scaled_diagonal_is_refused() {
    let system = equations([[2.0, 1.0], [1.0, 3.0]], [1.0, 2.0]);
    for tiny in [1e-161, 1e-162] {
        let refused = system.scaled_step(&[tiny, tiny]);
        assert_eq!(refused, Err(VioError::InvalidParameter), "{tiny}");
    }
    // Far apart scales that keep every scaled diagonal entry normal still solve.
    let step = system.scaled_step(&[1e-100, 1e100]).unwrap();
    for (actual, expected) in step.into_iter().zip([0.2, 0.6]) {
        assert!((actual - expected).abs() < 1e-12, "{step:?}");
    }
    // A diagonal that is zero before scaling is singular, not a bad scale.
    let singular = equations([[0.0]], [1.0]);
    assert_eq!(singular.scaled_step(&[1.0]), Err(VioError::SingularMatrix));
}

#[test]
fn damping_is_added_in_scaled_units() {
    let system = equations([[2.0, 1.0], [1.0, 3.0]], [1.0, 2.0]);
    let (step, _) = system.scaled_damped_step(&[1.0, 1000.0], 1.0).unwrap();
    let expected = [1_000_001.0 / 8_000_003.0, 5_000_000.0 / 8_000_003.0];
    for (actual, expected) in step.into_iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-12, "{step:?}");
    }
}

#[test]
fn a_unit_scale_matches_the_unscaled_damped_step() {
    let coupled = equations([[2.0, 1.0], [1.0, 3.0]], [1.0, 2.0]);
    let subnormal = equations([[1e-310, 0.0], [0.0, 3.0]], [1.0, 2.0]);
    for system in [coupled, subnormal] {
        let scaled = system.scaled_damped_step(&[1.0, 1.0], 1.0);
        assert_eq!(scaled, system.damped_step(1.0));
        assert!(scaled.is_ok(), "{scaled:?}");
    }
}

#[test]
fn a_damped_step_refuses_bad_damping_and_scales() {
    let system = equations([[2.0, 1.0], [1.0, 3.0]], [1.0, 2.0]);
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        let refused = system.scaled_damped_step(&[1.0, 1.0], bad);
        assert_eq!(refused.err(), system.damped_step(bad).err(), "{bad}");
    }
    for (bad, error) in [
        (0.0, VioError::InvalidParameter),
        (f64::NAN, VioError::NonFiniteInput),
        (1e-161, VioError::InvalidParameter),
    ] {
        let refused = system.scaled_damped_step(&[1.0, bad], 1.0);
        assert_eq!(refused, Err(error), "{bad}");
    }
}
