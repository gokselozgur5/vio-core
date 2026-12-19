#![forbid(unsafe_code)]

use vio_backend::{DensePrior, KeyframeWindow, NavigationState, NormalEquations, RobustLoss};
use vio_math::{Se3, So3, Vec3, VioError};

const LOSS: RobustLoss = RobustLoss::Huber { scale: 1.0 };

fn relative_batch(points: [NavigationState; 2]) -> Result<NormalEquations<30>, VioError> {
    let rows = std::array::from_fn(|axis| {
        let mut row = [0.0; 30];
        for (frame, point) in points.iter().enumerate() {
            let sign = if frame == 0 { -1.0 } else { 1.0 };
            let [[x], [y], _] = point.pose.trans.into_rows();
            let [[vx], [vy], _] = point.velocity.into_rows();
            // Subtract the motion induced by unit world yaw before differencing.
            let yaw_correction = [y, -x, 0.0, 0.0, 0.0, 0.0, vy, -vx];
            row[15 * frame + axis] = sign;
            row[15 * frame + 5] += sign * yaw_correction.get(axis).copied().unwrap_or(0.0);
        }
        row
    });
    let mut batch = NormalEquations::default();
    batch.add_block(LOSS, &[0.0; 15], &rows)?;
    for axis in [3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14] {
        let mut row = [0.0; 30];
        row[axis] = 1.0;
        let [[vx], [vy], _] = points[0].velocity.into_rows();
        row[5] = match axis {
            6 => vy,
            7 => -vx,
            _ => 0.0,
        };
        batch.add_block(LOSS, &[0.0], &[row])?;
    }
    Ok(batch)
}

fn state(index: usize) -> NavigationState {
    let t = index as f64;
    NavigationState {
        pose: Se3 {
            trans: Vec3::from_rows([[0.4 * t], [0.2 * t * t], [-0.1 * t]]),
            ..Se3::identity()
        },
        velocity: Vec3::from_rows([[0.4], [0.4 * t], [-0.1]]),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    }
}

fn evictions(
    observe_gauge: bool,
    mut check: impl FnMut(usize, &DensePrior<30, 2>, &KeyframeWindow<3>),
) {
    let mut window = KeyframeWindow::<3>::new();
    let mut oldest = window.insert(state(0)).unwrap();
    let mut middle = window.insert(state(1)).unwrap();
    let mut previous: Option<DensePrior<30, 2>> = None;
    for cycle in 1..=6 {
        let newest = window.insert(state(cycle + 1)).unwrap();
        let mut frames = [oldest, middle, newest];
        if cycle % 2 == 0 {
            frames.reverse();
        }
        let points = frames.map(|frame| *window.first_estimate(frame).unwrap());
        let mut batch = NormalEquations::<45>::default();
        for start in [0, 1] {
            let pair = relative_batch([points[start], points[start + 1]])
                .unwrap_or_else(|error| panic!("cycle {cycle}, pair {start}: {error:?}"));
            for (row, entries) in pair.hessian.iter().enumerate() {
                for (column, entry) in entries.iter().enumerate() {
                    batch.hessian[15 * start + row][15 * start + column] += entry;
                }
            }
        }
        if let Some(prior) = previous {
            prior
                .add_at_first_estimates(&window, &frames, &mut batch)
                .unwrap_or_else(|error| panic!("cycle {cycle}: assembling prior: {error:?}"));
        }
        if observe_gauge {
            let offset = 15 * frames.iter().position(|&frame| frame == newest).unwrap();
            for axis in [0, 1, 2, 5] {
                batch.hessian[offset + axis][offset + axis] += 1.0;
            }
        }
        let prior = window
            .marginalize_frame::<45, 30, 2>(&frames, oldest, &batch)
            .unwrap_or_else(|error| panic!("cycle {cycle}: marginalization: {error:?}"));
        let retained = if cycle % 2 == 0 {
            [newest, middle]
        } else {
            [middle, newest]
        };
        assert_eq!(prior.frames(), &retained, "cycle {cycle}");
        check(cycle, &prior, &window);
        previous = Some(prior);
        oldest = middle;
        middle = newest;
    }
}

const GAUGE_RATIO: f64 = 1e-9;

#[test]
fn repeated_eviction_preserves_four_small_eigenvalues() {
    for observe_gauge in [false, true] {
        evictions(observe_gauge, |cycle, prior, _| {
            let eigenvalues = spectrum(prior.quadratic().hessian);
            let gap = eigenvalues[4];
            let largest = *eigenvalues.last().unwrap();
            eprintln!("cycle {cycle}, gauge observed {observe_gauge}: {eigenvalues:?}");
            assert!(
                eigenvalues.iter().all(|value| value.is_finite())
                    && largest > 0.0
                    && gap > GAUGE_RATIO * largest
                    && eigenvalues[0] >= -64.0 * f64::EPSILON * largest,
                "cycle {cycle}: invalid prior spectrum {eigenvalues:?}"
            );
            if observe_gauge {
                assert!(
                    eigenvalues[0] / gap >= GAUGE_RATIO,
                    "cycle {cycle}: control retained a null direction: {eigenvalues:?}"
                );
            } else {
                assert!(
                    eigenvalues[..4]
                        .iter()
                        .all(|value| value.abs() / gap < GAUGE_RATIO),
                    "cycle {cycle}: gauge eigenvalues exceeded the ratio: {eigenvalues:?}"
                );
            }
        });
    }
}

// Householder tridiagonalization followed by Sturm bisection.
fn spectrum<const N: usize>(mut matrix: [[f64; N]; N]) -> [f64; N] {
    let mut off_diagonal = [0.0; N];
    for (k, off) in off_diagonal.iter_mut().take(N - 1).enumerate() {
        let mut v: [f64; N] = std::array::from_fn(|i| if i > k { matrix[i][k] } else { 0.0 });
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm == 0.0 {
            continue;
        }
        *off = -norm.copysign(v[k + 1]);
        v[k + 1] -= *off;
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        let w = matrix.map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum::<f64>());
        let projection: f64 = v.iter().zip(w).map(|(a, b)| a * b).sum();
        for (i, row) in matrix.iter_mut().enumerate().skip(k + 1) {
            for (j, entry) in row.iter_mut().enumerate().skip(k + 1) {
                *entry += 4.0 * projection * v[i] * v[j] - 2.0 * (v[i] * w[j] + w[i] * v[j]);
            }
        }
    }
    let diagonal: [f64; N] = std::array::from_fn(|i| matrix[i][i]);
    let bound = diagonal.iter().map(|x| x.abs()).fold(0.0, f64::max)
        + 2.0 * off_diagonal.iter().map(|x| x.abs()).fold(0.0, f64::max)
        + 1.0;
    std::array::from_fn(|rank| {
        let (mut low, mut high) = (-bound, bound);
        for _ in 0..64 {
            let shift = (low + high) * 0.5;
            let mut pivot = diagonal[0] - shift;
            let mut below = usize::from(pivot <= 0.0);
            for (&d, &off) in diagonal[1..].iter().zip(&off_diagonal) {
                if pivot.abs() < 1e-30 {
                    pivot = -1e-30;
                }
                pivot = d - shift - off * off / pivot;
                below += usize::from(pivot <= 0.0);
            }
            if below <= rank {
                low = shift;
            } else {
                high = shift;
            }
        }
        (low + high) * 0.5
    })
}

#[test]
fn world_translation_and_yaw_preserve_prior_cost() {
    const STEP: f64 = 1e-5;
    for observe_gauge in [false, true] {
        evictions(observe_gauge, |cycle, prior, window| {
            let baseline = prior.cost(window).unwrap();
            let roll_cost_per_step_squared = 0.5 * prior.quadratic().hessian[3][3];
            assert!(roll_cost_per_step_squared > 0.0, "cycle {cycle}");
            for direction in 0..4 {
                for step in [-STEP, STEP] {
                    let translation = Vec3::from_rows(std::array::from_fn(|i| {
                        [if i == direction { step } else { 0.0 }]
                    }));
                    let yaw = if direction == 3 { step } else { 0.0 };
                    let rotation = So3::exp(&Vec3::from_rows([[0.0], [0.0], [yaw]])).unwrap();
                    let world_transform = Se3 {
                        rot: rotation,
                        trans: translation,
                    };
                    let mut perturbed = window.clone();
                    for &frame in prior.frames() {
                        let origin = window.first_estimate(frame).unwrap();
                        let increment = world_increment(origin, &world_transform).unwrap();
                        perturbed.apply_increment(frame, &increment).unwrap();
                    }
                    let change = prior.cost(&perturbed).unwrap() - baseline;
                    let ratio = change / (step * step * roll_cost_per_step_squared);
                    assert!(
                        if observe_gauge { ratio > 1e-8 } else { ratio.abs() < 1e-8 },
                        "cycle {cycle}, direction {direction}, step {step}, gauge observed {observe_gauge}: cost change {change:e}, ratio {ratio:e}"
                    );
                }
            }
        });
    }
}

fn world_increment(origin: &NavigationState, transform: &Se3<f64>) -> Result<[f64; 15], VioError> {
    let pose = transform.compose(&origin.pose)?;
    let relative = origin.pose.inverse()?.compose(&pose)?;
    let velocity = transform.rot.act(&origin.velocity)?.into_rows();
    let mut increment = [0.0; 15];
    increment[..6].copy_from_slice(&relative.log()?.into_rows().map(|[x]| x));
    for (i, ([value], [reference])) in velocity
        .into_iter()
        .zip(origin.velocity.into_rows())
        .enumerate()
    {
        increment[6 + i] = value - reference;
    }
    Ok(increment)
}

#[test]
fn spectrum_resolves_negative_repeated_and_zero_modes() {
    let eigenvalues = spectrum([
        [1.0, 2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 3.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]);
    for (value, expected) in eigenvalues.into_iter().zip([-1.0, 0.0, 3.0, 3.0]) {
        assert!((value - expected).abs() < 1e-13, "{eigenvalues:?}");
    }
}
