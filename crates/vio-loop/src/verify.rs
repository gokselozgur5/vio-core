//! Geometric gate for loop proposals.
//!
//! A proposal is accepted only when a similarity fitted to matched 3-D points
//! has enough spread inliers. The visual score can reject, never accept.

use vio_math::{estimate_similarity, Sim3, Vec3, VioError};

/// Smallest RMS distance of the inliers from their best line, in units of
/// `max_residual`. Below that distance, residuals inside the tolerance can turn
/// the fit about the line by 0.25 rad or more.
const MIN_LINE_OFFSET_RESIDUALS: f64 = 4.0;

/// Thresholds of the loop gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopGateConfig {
    pub min_visual_score: f64,
    /// Largest inlier residual, in target units.
    pub max_residual: f64,
    pub min_inliers: usize,
    /// Smallest RMS distance of the inliers from their centroid, required of
    /// the source and of the target points.
    pub min_spread: f64,
}

/// Why a loop proposal was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopGateError {
    InvalidInput(VioError),
    LowVisualScore,
    InsufficientSupport,
    Clustered,
}

fn validate(
    score: f64,
    source: &[Vec3<f64>],
    target: &[Vec3<f64>],
    weights: usize,
    config: LoopGateConfig,
) -> Result<(), VioError> {
    let limits = [
        config.min_visual_score,
        config.max_residual,
        config.min_spread,
    ];
    let points = source.iter().chain(target);
    let values = points.flat_map(|p| p.into_rows()).flatten();
    if !values.chain(limits).chain([score]).all(f64::is_finite) {
        return Err(VioError::NonFiniteInput);
    }
    let n = source.len();
    let unequal = target.len() != n || weights != n;
    if unequal || config.min_inliers < 4 || config.max_residual < 0.0 || config.min_spread < 0.0 {
        return Err(VioError::InvalidParameter);
    }
    Ok(())
}

/// Writes the inlier mask of `fit` and returns the inlier count.
fn mark(
    fit: &Sim3<f64>,
    source: &[Vec3<f64>],
    target: &[Vec3<f64>],
    weights: &mut [f64],
    max_residual: f64,
) -> usize {
    let mut count = 0;
    for ((p, q), weight) in source.iter().zip(target).zip(weights) {
        let inlier = fit.act(p).is_ok_and(|moved| {
            let (a, b) = (moved.into_rows(), q.into_rows());
            let squared: f64 = (0..3)
                .map(|k| (a[k][0] - b[k][0]) * (a[k][0] - b[k][0]))
                .sum();
            squared <= max_residual * max_residual
        });
        *weight = if inlier { 1.0 } else { 0.0 };
        count += usize::from(inlier);
    }
    count
}

/// Mean squared distance of the inlier points from their centroid.
fn spread_squared(source: &[Vec3<f64>], weights: &[f64], count: usize) -> f64 {
    let n = count as f64;
    let inliers = || source.iter().zip(weights).filter(|(_, &w)| w > 0.0);
    (0..3)
        .map(|k| {
            let mean: f64 = inliers().map(|(p, _)| p.into_rows()[k][0] / n).sum();
            let squares = inliers().map(|(p, _)| p.into_rows()[k][0] - mean);
            squares.map(|d| d * d / n).sum::<f64>()
        })
        .sum()
}

/// Estimate of the mean squared distance of the inlier points from their best
/// line: the sum of the principal 2x2 minors of their covariance over its trace.
fn line_offset_squared(source: &[Vec3<f64>], weights: &[f64], count: usize) -> f64 {
    let n = count as f64;
    let inliers = || source.iter().zip(weights).filter(|(_, &w)| w > 0.0);
    let mean: [f64; 3] =
        core::array::from_fn(|k| inliers().map(|(p, _)| p.into_rows()[k][0] / n).sum());
    let mut c = [[0.0; 3]; 3];
    for (p, _) in inliers() {
        let rows = p.into_rows();
        let d: [f64; 3] = core::array::from_fn(|k| rows[k][0] - mean[k]);
        for (row, a) in c.iter_mut().zip(d) {
            for (cell, b) in row.iter_mut().zip(d) {
                *cell += a * b / n;
            }
        }
    }
    let trace = c[0][0] + c[1][1] + c[2][2];
    if trace <= 0.0 {
        return 0.0;
    }
    let minor = |i: usize, j: usize| c[i][i] * c[j][j] - c[i][j] * c[i][j];
    (minor(0, 1) + minor(0, 2) + minor(1, 2)) / trace
}

/// The three-point hypothesis with the most inliers; the first wins a tie.
fn best_hypothesis(
    source: &[Vec3<f64>],
    target: &[Vec3<f64>],
    weights: &mut [f64],
    max_residual: f64,
) -> Option<Sim3<f64>> {
    let n = source.len();
    let mut best = None;
    let mut most = 0;
    for i in 0..n {
        let picks = [i, (i + n / 3) % n, (i + 2 * n / 3) % n];
        let (from, to) = (picks.map(|k| source[k]), picks.map(|k| target[k]));
        let Ok(fit) = estimate_similarity(&from, &to, &[1.0; 3]) else {
            continue;
        };
        let count = mark(&fit, source, target, weights, max_residual);
        if count > most {
            (best, most) = (Some(fit), count);
        }
    }
    best
}

/// Fits `target = S(source)` and writes 1 to `weights` for each inlier, else 0.
///
/// The inliers must determine all three rotation axes: inliers whose distance
/// from their best line, in target units, is under four times `max_residual`
/// give `InsufficientSupport`.
///
/// `weights` is meaningful only when the result is `Ok`.
pub fn verify_loop(
    visual_score: f64,
    source: &[Vec3<f64>],
    target: &[Vec3<f64>],
    weights: &mut [f64],
    config: LoopGateConfig,
) -> Result<Sim3<f64>, LoopGateError> {
    validate(visual_score, source, target, weights.len(), config)
        .map_err(LoopGateError::InvalidInput)?;
    if visual_score < config.min_visual_score {
        return Err(LoopGateError::LowVisualScore);
    }
    let unsupported = LoopGateError::InsufficientSupport;
    let max = config.max_residual;
    let best = best_hypothesis(source, target, weights, max).ok_or(unsupported)?;
    mark(&best, source, target, weights, max);
    let fit = estimate_similarity(source, target, weights).map_err(|_| unsupported)?;
    let count = mark(&fit, source, target, weights, max);
    if count < config.min_inliers {
        return Err(unsupported);
    }
    let least = config.min_spread * config.min_spread;
    let spread = |points: &[Vec3<f64>]| spread_squared(points, weights, count);
    if spread(source) < least || spread(target) < least {
        return Err(LoopGateError::Clustered);
    }
    let offset = fit.scale * fit.scale * line_offset_squared(source, weights, count);
    let least_offset = MIN_LINE_OFFSET_RESIDUALS * max;
    if offset < least_offset * least_offset {
        return Err(unsupported);
    }
    Ok(fit)
}
