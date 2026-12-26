/// Why a dataset audit did not clear the streams for estimation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DatasetAuditError {
    EmptyStream,
    NonPositivePeriod,
    Anomalies(Box<DatasetAuditReport>),
}

/// Synchronization findings. Rows are zero-based indices into the input slices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetAuditReport {
    /// Image frames absent from holes in the image stream.
    pub missing_images: u64,
    /// Row that ends the earliest hole.
    pub first_missing_row: Option<usize>,
    /// Rows, in either stream, that repeat an earlier stamp of that stream.
    pub duplicate_times: usize,
    pub first_image_duplicate_row: Option<usize>,
    pub first_inertial_duplicate_row: Option<usize>,
    /// First row whose stamp is below the row before it.
    pub first_image_unordered_row: Option<usize>,
    pub first_inertial_unordered_row: Option<usize>,
    pub largest_inertial_gap_ns: u64,
    /// Row that ends the earliest of the largest inertial gaps.
    pub largest_inertial_gap_row: Option<usize>,
    /// Time covered by both streams.
    pub overlap_ns: u64,
}
