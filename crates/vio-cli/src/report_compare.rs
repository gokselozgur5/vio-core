use crate::metrics::validate_metrics;
use crate::SequenceMetrics;
use std::collections::BTreeMap;
use std::fmt;

/// Which of the two compared reports a record came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReportSide {
    Baseline,
    Candidate,
}

/// Why two reports could not be compared.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompareError {
    DuplicateSequence {
        side: ReportSide,
        sequence: String,
    },
    NonFinite {
        side: ReportSide,
        sequence: String,
    },
    /// A record that the metrics writers would refuse.
    InvalidRecord {
        side: ReportSide,
        sequence: String,
    },
}

impl fmt::Display for CompareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (side, problem, sequence) = match self {
            Self::DuplicateSequence { side, sequence } => (side, "repeats", sequence),
            Self::NonFinite { side, sequence } => {
                (side, "has a non-finite error value in", sequence)
            }
            Self::InvalidRecord { side, sequence } => (side, "has an invalid record in", sequence),
        };
        let side = match side {
            ReportSide::Baseline => "baseline",
            ReportSide::Candidate => "candidate",
        };
        write!(f, "{side} report {problem} sequence {sequence:?}")
    }
}

impl std::error::Error for CompareError {}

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
    /// In both reports, but with a different alignment or RPE interval.
    pub not_comparable: Vec<String>,
}

fn by_sequence(
    records: &[SequenceMetrics],
    side: ReportSide,
) -> Result<BTreeMap<&str, &SequenceMetrics>, CompareError> {
    let mut map = BTreeMap::new();
    for record in records {
        let errors = [
            record.ate_rmse_m,
            record.rpe_translation_rmse_m,
            record.rpe_rotation_rmse_rad,
        ];
        if !errors.into_iter().all(f64::is_finite) {
            let sequence = record.sequence.clone();
            return Err(CompareError::NonFinite { side, sequence });
        }
        if validate_metrics(record).is_err() {
            let sequence = record.sequence.clone();
            return Err(CompareError::InvalidRecord { side, sequence });
        }
        if map.insert(record.sequence.as_str(), record).is_some() {
            let sequence = record.sequence.clone();
            return Err(CompareError::DuplicateSequence { side, sequence });
        }
    }
    Ok(map)
}

/// Joins two reports by sequence name, independent of record order.
pub fn compare_reports(
    baseline: &[SequenceMetrics],
    candidate: &[SequenceMetrics],
) -> Result<ReportComparison, CompareError> {
    let baseline = by_sequence(baseline, ReportSide::Baseline)?;
    let mut candidate = by_sequence(candidate, ReportSide::Candidate)?;
    let mut report = ReportComparison::default();
    for (name, old) in baseline {
        let Some(new) = candidate.remove(name) else {
            report.only_in_baseline.push(name.to_string());
            continue;
        };
        if old.alignment != new.alignment || old.rpe_interval_ns != new.rpe_interval_ns {
            report.not_comparable.push(name.to_string());
            continue;
        }
        report.changes.push(SequenceChange {
            sequence: name.to_string(),
            ate_rmse_m: new.ate_rmse_m - old.ate_rmse_m,
            rpe_translation_rmse_m: new.rpe_translation_rmse_m - old.rpe_translation_rmse_m,
            rpe_rotation_rmse_rad: new.rpe_rotation_rmse_rad - old.rpe_rotation_rmse_rad,
        });
    }
    report.only_in_candidate = candidate.keys().map(|name| name.to_string()).collect();
    Ok(report)
}
