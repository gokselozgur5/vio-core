//! Ranking of keyframes by the visual words they share with a query.
//!
//! A histogram holds one non-negative weight per word; a word number is the
//! leaf returned by `Vocabulary::query`. The score is the L1 similarity of the
//! sum-normalized histograms, `1 - 0.5 * sum|a - b|`, clamped to `[0, 1]`.
//! An empty (all-zero) histogram on either side scores 0.

use vio_math::VioError;

/// A stored keyframe and its word histogram.
#[derive(Debug, Clone, Copy)]
pub struct Keyframe<'a> {
    pub frame: u64,
    pub histogram: &'a [f32],
}

/// A ranked keyframe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    pub frame: u64,
    pub score: f32,
}

/// Writes the best `out.len()` keyframes to `out`, best first, and returns
/// how many were written. Equal scores put the earlier frame id first.
///
/// Keyframes within `exclusion` frame ids of `query_frame` are skipped.
///
/// A non-finite weight is `NonFiniteInput`. A negative weight, an overflowing
/// sum or a length other than the query's is `InvalidParameter`. The contents
/// of `out` are unspecified after an error.
pub fn rank(
    query_frame: u64,
    query: &[f32],
    keyframes: &[Keyframe],
    exclusion: u64,
    out: &mut [Candidate],
) -> Result<usize, VioError> {
    let query_sum = total(query)?;
    let mut len = 0;
    for &Keyframe { frame, histogram } in keyframes {
        if histogram.len() != query.len() {
            return Err(VioError::InvalidParameter);
        }
        let sum = total(histogram)?;
        if frame.abs_diff(query_frame) <= exclusion {
            continue;
        }
        let score = similarity(query, query_sum, histogram, sum);
        len = place(out, len, Candidate { frame, score });
    }
    Ok(len)
}

/// Inserts a candidate into the ranked `out[..len]` and returns the new length.
pub(crate) fn place(out: &mut [Candidate], len: usize, new: Candidate) -> usize {
    let Candidate { frame, score } = new;
    let at =
        out[..len].partition_point(|c| c.score > score || (c.score == score && c.frame < frame));
    if at == out.len() {
        return len;
    }
    let len = (len + 1).min(out.len());
    out[at..len].rotate_right(1);
    out[at] = new;
    len
}

/// Sum of the weights of a valid histogram.
pub(crate) fn total(histogram: &[f32]) -> Result<f32, VioError> {
    if !histogram.iter().all(|weight| weight.is_finite()) {
        return Err(VioError::NonFiniteInput);
    }
    let sum: f32 = histogram.iter().sum();
    if histogram.iter().any(|&weight| weight < 0.0) || !sum.is_finite() {
        return Err(VioError::InvalidParameter);
    }
    Ok(sum)
}

fn similarity(a: &[f32], a_sum: f32, b: &[f32], b_sum: f32) -> f32 {
    let pairs = a.iter().zip(b);
    let apart = pairs.map(|(&a, &b)| term(a, a_sum, b, b_sum)).sum();
    score(a_sum, b_sum, apart)
}

/// The distance one word adds between two sum-normalized histograms.
pub(crate) fn term(a: f32, a_sum: f32, b: f32, b_sum: f32) -> f32 {
    let (a, b) = (a / a_sum, b / b_sum);
    (a - b).max(b - a)
}

/// The score of two histograms from their sums and summed [`term`]s.
pub(crate) fn score(a_sum: f32, b_sum: f32, apart: f32) -> f32 {
    if a_sum == 0.0 || b_sum == 0.0 {
        return 0.0;
    }
    (1.0 - 0.5 * apart).clamp(0.0, 1.0)
}
