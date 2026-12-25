use crate::TimedPose;
use std::collections::{BTreeMap, VecDeque};

/// Why timestamp association could not be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StampPairError {
    NonMonotonicTimestamp,
}

/// One-to-one timestamp associations and counts of samples left on each side.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StampPairReport {
    /// Pairs of (reference index, estimate index) in reference input order.
    pub pairs: Vec<(usize, usize)>,
    pub unused_estimates: usize,
    pub unmatched_references: usize,
}

/// Associates each reference, in input order, with the nearest unused estimate
/// within the inclusive nanosecond bound. Ties favor the earlier timestamp,
/// then the earlier estimate index.
///
/// Both tracks must be in nondecreasing timestamp order. Pose values are
/// unused. Empty tracks or a bound that admits no pairs produce a report with
/// zero pairs.
pub fn associate_stamps(
    estimated: &[TimedPose],
    reference: &[TimedPose],
    max_distance_ns: u64,
) -> Result<StampPairReport, StampPairError> {
    if !estimated.is_sorted_by_key(|pose| pose.timestamp_ns)
        || !reference.is_sorted_by_key(|pose| pose.timestamp_ns)
    {
        return Err(StampPairError::NonMonotonicTimestamp);
    }

    let mut unused: BTreeMap<i64, VecDeque<usize>> = BTreeMap::new();
    for (index, pose) in estimated.iter().enumerate() {
        unused
            .entry(pose.timestamp_ns)
            .or_default()
            .push_back(index);
    }

    let mut pairs = Vec::new();
    for (reference_index, pose) in reference.iter().enumerate() {
        let timestamp = pose.timestamp_ns;
        let earlier = unused.range(..timestamp).next_back();
        let later = unused.range(timestamp..).next();
        // The closest available estimate must be one of the two neighbors.
        let Some(estimate_timestamp) = earlier
            .into_iter()
            .chain(later)
            .map(|(&stamp, _)| stamp)
            .min_by_key(|&stamp| (timestamp.abs_diff(stamp), stamp))
            .filter(|&stamp| timestamp.abs_diff(stamp) <= max_distance_ns)
        else {
            continue;
        };

        let indices = unused
            .get_mut(&estimate_timestamp)
            .expect("selected timestamp exists");
        let estimate_index = indices.pop_front().expect("unused timestamp has an index");
        if indices.is_empty() {
            unused.remove(&estimate_timestamp);
        }
        pairs.push((reference_index, estimate_index));
    }

    Ok(StampPairReport {
        unused_estimates: estimated.len() - pairs.len(),
        unmatched_references: reference.len() - pairs.len(),
        pairs,
    })
}
