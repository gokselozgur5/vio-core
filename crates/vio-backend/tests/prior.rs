use vio_backend::{KeyframeWindow, NavigationState, NormalEquations};
use vio_math::{Cholesky, Matrix, Se3, Vec3};

fn state() -> NavigationState {
    NavigationState {
        pose: Se3::identity(),
        velocity: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    }
}

#[test]
fn conditioning_clamps_the_spectrum_and_is_exactly_symmetric() {
    let mut window = KeyframeWindow::<2>::new();
    let evicted = window.insert(state()).unwrap();
    let retained = window.insert(state()).unwrap();
    let mut batch = NormalEquations::<30>::default();
    for (i, row) in batch.hessian.iter_mut().enumerate() {
        row[i] = if i < 15 { 1.0 } else { 0.0 };
    }
    batch.hessian[15][15] = 3.0;
    batch.hessian[16][16] = 3.0;
    batch.hessian[17][17] = -1.0;
    batch.hessian[15][16] = 2.0;
    batch.hessian[16][15] = 2.0;
    let prior = window
        .marginalize_frame::<30, 15, 1>(&[evicted, retained], evicted, &batch)
        .unwrap();
    let h = &prior.quadratic().hessian;
    for (i, row) in h.iter().enumerate() {
        for (j, &x) in row.iter().enumerate() {
            assert_eq!(x.to_bits(), h[j][i].to_bits());
            if i >= 2 || j >= 2 {
                assert_eq!(x, 0.0);
            }
        }
    }
    let trace = h[0][0] + h[1][1];
    let spread = (h[0][0] - h[1][1]).hypot(2.0 * h[0][1]);
    assert!(trace >= spread);
    assert!((0.5 * (trace - spread) - 1.0).abs() < 1e-14);
    assert!((0.5 * (trace + spread) - 5.0).abs() < 1e-14);
}
#[test]
fn retained_cost_matches_constrained_batch_after_eviction() {
    let mut window = KeyframeWindow::<2>::new();
    let retained = window.insert(state()).unwrap();
    let evicted = window.insert(state()).unwrap();
    let mut batch = NormalEquations::<30> {
        cost: 7.0,
        ..Default::default()
    };
    for (i, row) in batch.hessian.iter_mut().enumerate() {
        row[i] = 4.0;
        row[(i + 15) % 30] = 1.5;
        batch.gradient[i] = (i as f64 - 9.0) / 13.0;
    }
    let prior = window
        .marginalize_frame::<30, 15, 1>(&[retained, evicted], evicted, &batch)
        .unwrap();
    let origin = prior.cost(&window).unwrap();
    let constrained_cost = |delta: [f64; 15]| {
        let mut system = batch.hessian;
        let rhs = Matrix::from_rows(core::array::from_fn(|i| {
            if i < 15 {
                [delta[i]]
            } else {
                [-batch.gradient[i] - (0..15).map(|j| system[i][j] * delta[j]).sum::<f64>()]
            }
        }));
        for (i, row) in system.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                if i < 15 || j < 15 {
                    *x = f64::from(u8::from(i == j));
                }
            }
        }
        let solution = Cholesky::factor(&Matrix::from_rows(system), 0.0)
            .unwrap()
            .solve(&rhs)
            .unwrap();
        batch
            .quadratic_cost(&solution.into_rows().map(|[x]| x))
            .unwrap()
    };
    let delta = core::array::from_fn(|i| (i as f64 - 6.0) / 50.0);
    window.apply_increment(retained, &delta).unwrap();
    let expected = constrained_cost(delta) - constrained_cost([0.0; 15]);
    assert!((origin - constrained_cost([0.0; 15])).abs() < 1e-12);
    assert!((prior.cost(&window).unwrap() - origin - expected).abs() < 1e-12);
}
#[test]
fn invalid_batches_preserve_frames_and_recycled_handles_stay_stale() {
    use vio_backend::WindowError;
    use vio_math::VioError;

    let mut window = KeyframeWindow::<2>::new();
    let evicted = window.insert(state()).unwrap();
    let retained = window.insert(state()).unwrap();
    let frames = [evicted, retained];
    let mut batch = NormalEquations::<30>::default();
    assert_eq!(
        window
            .marginalize_frame::<30, 15, 1>(&frames, evicted, &batch)
            .unwrap_err(),
        WindowError::Numerical(VioError::SingularMatrix)
    );
    batch.gradient[29] = f64::NAN;
    assert_eq!(
        window
            .marginalize_frame::<30, 15, 1>(&frames, evicted, &batch)
            .unwrap_err(),
        WindowError::Numerical(VioError::NonFiniteInput)
    );
    assert_eq!(window.get(evicted), Ok(&state()));
    batch.gradient[29] = 0.0;
    for (i, row) in batch.hessian.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    assert_eq!(
        window
            .marginalize_frame::<30, 14, 1>(&frames, evicted, &batch)
            .unwrap_err(),
        WindowError::Numerical(VioError::InvalidParameter)
    );
    let prior = window
        .marginalize_frame::<30, 15, 1>(&frames, evicted, &batch)
        .unwrap();
    let replacement = window.insert(state()).unwrap();
    assert_ne!(replacement, evicted);
    assert_eq!(window.get(evicted), Err(WindowError::StaleHandle));
    assert_eq!(prior.frames(), &[retained]);
    window.remove(retained).unwrap();
    window.insert(state()).unwrap();
    assert_eq!(prior.cost(&window), Err(WindowError::StaleHandle));
}
#[test]
fn prior_survives_reordered_batches_and_consecutive_evictions() {
    let mut window = KeyframeWindow::<3>::new();
    let a = window.insert(state()).unwrap();
    let b = window.insert(state()).unwrap();
    let c = window.insert(state()).unwrap();
    let mut batch = NormalEquations::<45>::default();
    for (i, row) in batch.hessian.iter_mut().enumerate() {
        row[i] = 4.0;
    }
    batch.hessian[6][36] = 1.0;
    batch.hessian[36][6] = 1.0;
    let mut delta = [0.0; 15];
    delta[6] = 2.0;
    window.apply_increment(c, &delta).unwrap();
    let prior = window
        .marginalize_frame::<45, 30, 2>(&[b, a, c], a, &batch)
        .unwrap();
    let replacement = window.insert(state()).unwrap();
    let frames = [replacement, c, b];
    let mut next = NormalEquations::<45>::default();
    for (i, row) in next.hessian[..15].iter_mut().enumerate() {
        row[i] = 2.0;
    }

    let mut live = next.clone();
    prior.add_to(&window, &frames, &mut live).unwrap();
    assert!((live.cost - 8.0).abs() < 1e-12);
    assert!((live.gradient[21] - 8.0).abs() < 1e-12);
    assert!((live.gradient[36] - 2.0).abs() < 1e-12);

    prior
        .add_at_first_estimates(&window, &frames, &mut next)
        .unwrap();
    assert_eq!(next.gradient, [0.0; 45]);
    let reduced = window
        .marginalize_frame::<45, 30, 2>(&frames, b, &next)
        .unwrap();
    assert_eq!(reduced.frames(), &[replacement, c]);
    assert!((reduced.quadratic().hessian[21][21] - 3.75).abs() < 1e-12);
    assert!((reduced.cost(&window).unwrap() - 7.5).abs() < 1e-12);
}
#[test]
fn conditioning_preserves_uncoupled_positive_modes_at_different_scales() {
    let mut window = KeyframeWindow::<2>::new();
    let evicted = window.insert(state()).unwrap();
    let retained = window.insert(state()).unwrap();
    let mut batch = NormalEquations::<30>::default();
    for (i, row) in batch.hessian[..15].iter_mut().enumerate() {
        row[i] = 1.0;
    }
    batch.hessian[15][15] = 1e300;
    batch.hessian[16][16] = 1e-300;
    batch.hessian[17][17] = -1.0;
    batch.hessian[17][18] = 2.0;
    batch.hessian[18][17] = 2.0;
    let prior = window
        .marginalize_frame::<30, 15, 1>(&[evicted, retained], evicted, &batch)
        .unwrap();
    assert_eq!(prior.quadratic().hessian[0][0], 1e300);
    assert_eq!(prior.quadratic().hessian[1][1], 1e-300);
    let h = &prior.quadratic().hessian;
    let trace = h[2][2] + h[3][3];
    let spread = (h[2][2] - h[3][3]).hypot(2.0 * h[2][3]);
    assert!((trace - spread).abs() < 1e-14);
    assert!((0.5 * (trace + spread) - 0.5 * (17.0_f64.sqrt() - 1.0)).abs() < 1e-14);
}

#[test]
fn asymmetric_batch_is_rejected_without_eviction() {
    use vio_backend::WindowError;
    use vio_math::VioError;

    let mut window = KeyframeWindow::<2>::new();
    let evicted = window.insert(state()).unwrap();
    let retained = window.insert(state()).unwrap();
    let mut batch = NormalEquations::<30>::default();
    for (i, row) in batch.hessian.iter_mut().enumerate() {
        row[i] = 4.0;
    }
    batch.hessian[15][16] = 3.0;
    batch.hessian[16][15] = 1.0;
    let result = window.marginalize_frame::<30, 15, 1>(&[evicted, retained], evicted, &batch);
    assert_eq!(window.get(evicted), Ok(&state()));
    assert_eq!(window.get(retained), Ok(&state()));
    assert_eq!(
        result.unwrap_err(),
        WindowError::Numerical(VioError::InvalidParameter)
    );
}

#[test]
fn conditioning_keeps_gradient_only_in_positive_modes() {
    let mut window = KeyframeWindow::<2>::new();
    let evicted = window.insert(state()).unwrap();
    let retained = window.insert(state()).unwrap();
    let mut batch = NormalEquations::<30>::default();
    for (i, row) in batch.hessian[..15].iter_mut().enumerate() {
        row[i] = 1.0;
    }
    batch.hessian[15][15] = 1.0;
    batch.hessian[16][16] = 1.0;
    batch.hessian[15][16] = 2.0;
    batch.hessian[16][15] = 2.0;
    batch.hessian[18][18] = 1e-300;
    batch.gradient[15..19].copy_from_slice(&[5.0, 1.0, 7.0, 1e-300]);

    let prior = window
        .marginalize_frame::<30, 15, 1>(&[evicted, retained], evicted, &batch)
        .unwrap();
    let quadratic = prior.quadratic();
    assert!((quadratic.gradient[0] - 3.0).abs() < 1e-14);
    assert!((quadratic.gradient[1] - 3.0).abs() < 1e-14);
    assert_eq!(quadratic.gradient[2], 0.0);
    assert_eq!(quadratic.gradient[3], 1e-300);
    assert_eq!(quadratic.hessian[3][3], 1e-300);

    let mut null_step = [0.0; 15];
    null_step[..3].copy_from_slice(&[2.0, -2.0, 4.0]);
    assert!(quadratic.quadratic_cost(&null_step).unwrap().abs() < 1e-14);
}

#[test]
fn a_large_gradient_does_not_hide_a_weak_one_in_a_zero_mode() {
    let mut window = KeyframeWindow::<2>::new();
    let evicted = window.insert(state()).unwrap();
    let retained = window.insert(state()).unwrap();
    let mut batch = NormalEquations::<30>::default();
    for (i, row) in batch.hessian[..15].iter_mut().enumerate() {
        row[i] = 1.0;
    }
    batch.hessian[15][15] = 1e12;
    batch.gradient[15] = 1e12;
    batch.gradient[16] = 1e-3;
    let prior = window
        .marginalize_frame::<30, 15, 1>(&[evicted, retained], evicted, &batch)
        .unwrap();
    assert_eq!(prior.quadratic().gradient[0], 1e12);
    assert_eq!(prior.quadratic().gradient[1], 0.0);
}

#[test]
fn a_large_gradient_elsewhere_keeps_a_weak_one_in_a_coupled_zero_mode() {
    let mut window = KeyframeWindow::<2>::new();
    let evicted = window.insert(state()).unwrap();
    let retained = window.insert(state()).unwrap();
    let mut batch = NormalEquations::<30>::default();
    for (i, row) in batch.hessian[..16].iter_mut().enumerate() {
        row[i] = 1.0;
    }
    batch.hessian[16][16..18].copy_from_slice(&[1.0, 1.0]);
    batch.hessian[17][16..18].copy_from_slice(&[1.0, 1.0]);
    batch.gradient[15] = 1e12;
    batch.gradient[16] = 1e-3;
    let prior = window
        .marginalize_frame::<30, 15, 1>(&[evicted, retained], evicted, &batch)
        .unwrap();
    let gradient = prior.quadratic().gradient;
    assert_eq!(gradient[0], 1e12);
    assert!(gradient[1..3].iter().all(|g| (g - 5e-4).abs() < 1e-17));
}

#[test]
fn conditioning_removes_gradient_in_a_rotated_exact_zero_mode() {
    let mut window = KeyframeWindow::<2>::new();
    let evicted = window.insert(state()).unwrap();
    let retained = window.insert(state()).unwrap();
    let mut batch = NormalEquations::<30>::default();
    for (i, row) in batch.hessian[..15].iter_mut().enumerate() {
        row[i] = 1.0;
    }
    batch.hessian[15][15..17].copy_from_slice(&[1.0, 1.0]);
    batch.hessian[16][15..17].copy_from_slice(&[1.0, 1.0]);
    batch.gradient[15..17].copy_from_slice(&[1.0, -1.0]);

    let prior = window
        .marginalize_frame::<30, 15, 1>(&[evicted, retained], evicted, &batch)
        .unwrap();
    assert!(prior.quadratic().gradient[..2]
        .iter()
        .all(|g| g.abs() < 1e-14));
}

fn diagonal_batch(first_diagonal: f64, cost: f64) -> NormalEquations<30> {
    let mut batch = NormalEquations {
        cost,
        ..Default::default()
    };
    for (i, row) in batch.hessian.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    batch.hessian[0][0] = first_diagonal;
    batch.gradient[0] = first_diagonal;
    batch
}

#[test]
fn exact_fit_priors_are_usable_by_the_next_damped_step() {
    for n in core::iter::once(3).chain(1..=256) {
        let mut window = KeyframeWindow::<2>::new();
        let evicted = window.insert(state()).unwrap();
        let retained = window.insert(state()).unwrap();
        let scale = f64::from(n);
        let batch = diagonal_batch(scale, 0.5 * scale);
        let prior = window
            .marginalize_frame::<30, 15, 1>(&[evicted, retained], evicted, &batch)
            .unwrap();
        let quadratic = prior.quadratic();
        assert!(quadratic.damped_step(1.0).is_ok(), "exact fit for n={n}");
        assert!(quadratic.cost.abs() <= 4.0 * f64::EPSILON * batch.cost);
    }
}

#[test]
fn scaled_exact_fits_remain_usable() {
    for scale in [2.0_f64.powi(-1000), 2.0_f64.powi(1000)] {
        let mut window = KeyframeWindow::<2>::new();
        let evicted = window.insert(state()).unwrap();
        let retained = window.insert(state()).unwrap();
        let batch = diagonal_batch(3.0 * scale, 1.5 * scale);
        let prior = window
            .marginalize_frame::<30, 15, 1>(&[evicted, retained], evicted, &batch)
            .unwrap();
        assert!(prior.quadratic().damped_step(1.0).is_ok());
        assert!(prior.quadratic().cost.abs() <= 4.0 * f64::EPSILON * batch.cost);
    }
}

#[test]
fn scaled_reductions_preserve_positive_residuals_and_reject_negative_costs() {
    use vio_backend::WindowError;
    use vio_math::VioError;

    // Twice each minimum is an even power of two, so the pivot root is exact.
    for minimum in [f64::from_bits(1 << 15), 0.5, 2.0_f64.powi(1021)] {
        let mut window = KeyframeWindow::<2>::new();
        let evicted = window.insert(state()).unwrap();
        let retained = window.insert(state()).unwrap();
        let frames = [evicted, retained];
        for cost in [0.0, minimum * (1.0 - 1.0 / 1024.0)] {
            let batch = diagonal_batch(2.0 * minimum, cost);
            assert_eq!(
                window
                    .marginalize_frame::<30, 15, 1>(&frames, evicted, &batch)
                    .unwrap_err(),
                WindowError::Numerical(VioError::InvalidParameter)
            );
            assert_eq!(window.get(evicted), Ok(&state()));
            assert_eq!(window.get(retained), Ok(&state()));
        }

        let cost = f64::from_bits(minimum.to_bits() + 1);
        let batch = diagonal_batch(2.0 * minimum, cost);
        let prior = window
            .marginalize_frame::<30, 15, 1>(&frames, evicted, &batch)
            .unwrap();
        assert_eq!(prior.quadratic().cost, cost - minimum);
    }
}
