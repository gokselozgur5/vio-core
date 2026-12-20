use std::io;

/// Rigid alignment recorded with a sequence summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Alignment {
    Se3,
}

impl Alignment {
    /// Stable label written to CSV and JSON records.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Se3 => "se3",
        }
    }
}

/// Per-sequence counts, units, alignment, and error statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct SequenceMetrics {
    pub sequence: String,
    pub matched: usize,
    pub discarded: usize,
    pub skipped: usize,
    pub alignment: Alignment,
    pub scale: f64,
    pub ate_rmse_m: f64,
    pub rpe_translation_rmse_m: f64,
    pub rpe_rotation_rmse_rad: f64,
    pub rpe_interval_ns: i64,
}

/// Why a metrics record could not be serialized.
#[derive(Debug)]
pub enum MetricsError {
    EmptySequence,
    InvalidValue,
    Io(io::Error),
}

impl From<io::Error> for MetricsError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}
