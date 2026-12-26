/// Why the ground truth mask could not be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruthMaskError {
    NonMonotonicTimestamp,
}

/// Consecutive estimate pairs backed by ground truth, with coverage counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TruthMaskReport {
    /// Pairs of consecutive estimate indices inside one reference island.
    pub pairs: Vec<(usize, usize)>,
    /// Estimates inside any island.
    pub covered_estimates: usize,
    pub total_estimates: usize,
}

/// Splits the reference wherever neighboring stamps are more than
/// `max_spacing_ns` apart, and keeps consecutive estimates that both lie in
/// the same island. Island ends are inclusive.
///
/// Both stamp slices must be in nondecreasing order.
pub fn mask_by_truth(
    reference_ns: &[i64],
    estimate_ns: &[i64],
    max_spacing_ns: u64,
) -> Result<TruthMaskReport, TruthMaskError> {
    if !reference_ns.is_sorted() || !estimate_ns.is_sorted() {
        return Err(TruthMaskError::NonMonotonicTimestamp);
    }

    let island_of = island_of(reference_ns, estimate_ns, max_spacing_ns);

    let pairs = island_of
        .windows(2)
        .enumerate()
        .filter(|(_, ends)| ends[0].is_some() && ends[0] == ends[1])
        .map(|(first, _)| (first, first + 1))
        .collect();

    Ok(TruthMaskReport {
        pairs,
        covered_estimates: island_of.iter().flatten().count(),
        total_estimates: estimate_ns.len(),
    })
}

/// The reference island that holds each estimate stamp, if any.
///
/// Both stamp slices must be in nondecreasing order.
pub(crate) fn island_of(
    reference_ns: &[i64],
    estimate_ns: &[i64],
    max_spacing_ns: u64,
) -> Vec<Option<usize>> {
    let islands: Vec<&[i64]> = reference_ns
        .chunk_by(|a, b| a.abs_diff(*b) <= max_spacing_ns)
        .collect();
    estimate_ns
        .iter()
        .map(|&stamp| {
            // The first island that has not ended before this stamp.
            let index = islands.partition_point(|island| island[island.len() - 1] < stamp);
            islands
                .get(index)
                .filter(|island| island[0] <= stamp)
                .map(|_| index)
        })
        .collect()
}
