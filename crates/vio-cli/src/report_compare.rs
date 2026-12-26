use crate::SequenceMetrics;
use std::collections::BTreeMap;

/// Which of the two compared reports a record came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReportSide {
    Baseline,
    Candidate,
}

/// Why two reports could not be compared.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompareError {
    DuplicateSequence { side: ReportSide, sequence: String },
}

/// Signed changes, candidate minus baseline, for one sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct SequenceChange {
    pub sequence: String,
    pub ate_rmse_m: f64,
    pub rpe_translation_rmse_m: f64,
    pub rpe_rotation_rmse_rad: f64,
}

/// Outcome of a comparison; every list is sorted by sequence name.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReportComparison {
    pub changes: Vec<SequenceChange>,
    pub only_in_baseline: Vec<String>,
    pub only_in_candidate: Vec<String>,
}
