use crate::{AteError, MetricsError, RpeError};

/// Why two tracks could not be summarized in one record.
#[derive(Debug)]
pub enum EvaluateError {
    Ate(AteError),
    Rpe(RpeError),
    Metrics(MetricsError),
}

impl From<AteError> for EvaluateError {
    fn from(error: AteError) -> Self {
        Self::Ate(error)
    }
}

impl From<RpeError> for EvaluateError {
    fn from(error: RpeError) -> Self {
        Self::Rpe(error)
    }
}

impl From<MetricsError> for EvaluateError {
    fn from(error: MetricsError) -> Self {
        Self::Metrics(error)
    }
}
