//! Ranking of keyframes by the visual words they share with a query.
//!
//! A histogram holds one non-negative weight per word; a word number is the
//! leaf returned by `Vocabulary::query`. The score is the L1 similarity of the
//! sum-normalized histograms, `1 - 0.5 * sum|a - b|`, clamped to `[0, 1]`.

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
pub fn rank(
    query_frame: u64,
    query: &[f32],
    keyframes: &[Keyframe],
    exclusion: u64,
    out: &mut [Candidate],
) -> Result<usize, VioError> {
    let query_sum: f32 = query.iter().sum();
    let mut len = 0;
    for &Keyframe { frame, histogram } in keyframes {
        if frame.abs_diff(query_frame) <= exclusion {
            continue;
        }
        let sum: f32 = histogram.iter().sum();
        let pairs = query.iter().zip(histogram);
        let apart: f32 = pairs
            .map(|(a, b)| {
                let (a, b) = (a / query_sum, b / sum);
                (a - b).max(b - a)
            })
            .sum();
        let score = (1.0 - 0.5 * apart).clamp(0.0, 1.0);
        let at = out[..len]
            .partition_point(|c| c.score > score || (c.score == score && c.frame < frame));
        if at < out.len() {
            len = (len + 1).min(out.len());
            out[at..len].rotate_right(1);
            out[at] = Candidate { frame, score };
        }
    }
    Ok(len)
}
