use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU64;

/// Why a dataset audit did not clear the streams for estimation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DatasetAuditError {
    EmptyStream,
    /// Fewer than the two inertial rows a solve needs to start.
    TooFewInertialRows,
    NonPositivePeriod,
    Anomalies(Box<DatasetAuditReport>),
}

impl fmt::Display for DatasetAuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyStream => f.write_str("the audit needs image and inertial rows"),
            Self::TooFewInertialRows => f.write_str("at least two inertial rows are required"),
            Self::NonPositivePeriod => f.write_str("the image period must be positive"),
            Self::Anomalies(report) => report.fmt(f),
        }
    }
}

impl std::error::Error for DatasetAuditError {}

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
    /// Row that ends the earliest inertial gap above the limit.
    pub first_excessive_inertial_gap_row: Option<usize>,
    /// Time covered by both streams.
    pub overlap_ns: u64,
    /// Image rows stamped before the first or after the last inertial stamp.
    pub images_outside_inertial: usize,
    /// First such row in input order.
    pub first_uncovered_image_row: Option<usize>,
}

/// Audits image and inertial stamps in nanoseconds. Input may be unordered:
/// holes and overlap are measured in time order. A hole counts
/// `round(gap / image_period_ns) - 1` missing images. An inertial gap equal to
/// `max_inertial_gap_ns` is within the limit.
pub fn audit_streams(
    images_ns: &[i64],
    inertial_ns: &[i64],
    image_period_ns: i64,
    max_inertial_gap_ns: NonZeroU64,
) -> Result<DatasetAuditReport, DatasetAuditError> {
    if images_ns.is_empty() || inertial_ns.is_empty() {
        return Err(DatasetAuditError::EmptyStream);
    }
    if inertial_ns.len() < 2 {
        return Err(DatasetAuditError::TooFewInertialRows);
    }
    let period = u64::try_from(image_period_ns)
        .ok()
        .filter(|&period| period > 0)
        .ok_or(DatasetAuditError::NonPositivePeriod)?;
    let (images, inertial) = (time_order(images_ns), time_order(inertial_ns));

    let (mut missing_images, mut first_missing_row) = (0_u64, None);
    for (gap, row) in gaps(&images) {
        let missing = (gap.saturating_add(period / 2) / period).saturating_sub(1);
        if missing > 0 {
            missing_images = missing_images.saturating_add(missing);
            first_missing_row.get_or_insert(row);
        }
    }
    // `min_by_key` keeps the earliest of equal gaps.
    let largest = gaps(&inertial).min_by_key(|&(gap, _)| u64::MAX - gap);
    let first_excessive_inertial_gap_row = gaps(&inertial)
        .find(|&(gap, _)| gap > max_inertial_gap_ns.get())
        .map(|(_, row)| row);
    let start = images.keys().next().max(inertial.keys().next());
    let end = images.keys().next_back().min(inertial.keys().next_back());
    let span = inertial.keys().next().zip(inertial.keys().next_back());
    let mut uncovered = (0..images_ns.len()).filter(|&row| {
        span.is_none_or(|(&first, &last)| !(first..=last).contains(&images_ns[row]))
    });
    let first_uncovered_image_row = uncovered.next();

    Ok(DatasetAuditReport {
        missing_images,
        first_missing_row,
        duplicate_times: images_ns.len() - images.len() + inertial_ns.len() - inertial.len(),
        first_image_duplicate_row: first_duplicate(images_ns, &images),
        first_inertial_duplicate_row: first_duplicate(inertial_ns, &inertial),
        first_image_unordered_row: first_unordered(images_ns),
        first_inertial_unordered_row: first_unordered(inertial_ns),
        largest_inertial_gap_ns: largest.map_or(0, |(gap, _)| gap),
        largest_inertial_gap_row: largest.map(|(_, row)| row),
        first_excessive_inertial_gap_row,
        overlap_ns: start
            .zip(end)
            .filter(|(start, end)| start < end)
            .map_or(0, |(start, end)| end.abs_diff(*start)),
        images_outside_inertial: first_uncovered_image_row.map_or(0, |_| 1 + uncovered.count()),
        first_uncovered_image_row,
    })
}

/// Each distinct stamp with the first row that holds it.
fn time_order(stamps: &[i64]) -> BTreeMap<i64, usize> {
    let mut rows = BTreeMap::new();
    for (row, &stamp) in stamps.iter().enumerate() {
        rows.entry(stamp).or_insert(row);
    }
    rows
}

/// Each step between neighboring stamps, with the row that ends it.
fn gaps(rows: &BTreeMap<i64, usize>) -> impl Iterator<Item = (u64, usize)> + '_ {
    rows.keys()
        .zip(rows.iter().skip(1))
        .map(|(&before, (&after, &row))| (after.abs_diff(before), row))
}

fn first_duplicate(stamps: &[i64], rows: &BTreeMap<i64, usize>) -> Option<usize> {
    (0..stamps.len()).find(|&row| rows[&stamps[row]] != row)
}

fn first_unordered(stamps: &[i64]) -> Option<usize> {
    stamps.windows(2).position(|w| w[1] < w[0]).map(|i| i + 1)
}

impl DatasetAuditReport {
    /// No missing, repeated or unordered rows, no inertial gap above the limit,
    /// and every image lies inside the inertial span, ends included.
    pub fn is_clean(&self) -> bool {
        self.missing_images == 0
            && self.duplicate_times == 0
            && self.first_image_unordered_row.is_none()
            && self.first_inertial_unordered_row.is_none()
            && self.images_outside_inertial == 0
            && self.first_excessive_inertial_gap_row.is_none()
    }
}

impl fmt::Display for DatasetAuditReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let at = |stream: &str, row: Option<usize>| match row {
            Some(row) => format!(" (first at {stream} row {row})"),
            None => String::new(),
        };
        let missing_at = at("image", self.first_missing_row);
        writeln!(f, "missing images: {}{missing_at}", self.missing_images)?;
        let images_at = at("image", self.first_image_duplicate_row);
        let inertial_at = at("inertial", self.first_inertial_duplicate_row);
        let duplicates = self.duplicate_times;
        writeln!(f, "duplicate times: {duplicates}{images_at}{inertial_at}")?;
        let images_at = at("image", self.first_image_unordered_row);
        let inertial_at = at("inertial", self.first_inertial_unordered_row);
        writeln!(f, "out of order:{images_at}{inertial_at}")?;
        let gap_at = at("inertial", self.largest_inertial_gap_row);
        let gap = self.largest_inertial_gap_ns;
        writeln!(f, "largest inertial gap: {gap} ns{gap_at}")?;
        let excessive_at = at("inertial", self.first_excessive_inertial_gap_row);
        writeln!(f, "inertial gap over limit:{excessive_at}")?;
        let uncovered_at = at("image", self.first_uncovered_image_row);
        let uncovered = self.images_outside_inertial;
        writeln!(f, "images outside inertial span: {uncovered}{uncovered_at}")?;
        write!(f, "overlap: {} ns", self.overlap_ns)
    }
}

/// Audits the streams and refuses them unless the report is clean, so that a
/// caller can stop before it starts a solve.
pub fn require_clean_streams(
    images_ns: &[i64],
    inertial_ns: &[i64],
    image_period_ns: i64,
    max_inertial_gap_ns: NonZeroU64,
) -> Result<DatasetAuditReport, DatasetAuditError> {
    let report = audit_streams(images_ns, inertial_ns, image_period_ns, max_inertial_gap_ns)?;
    if report.is_clean() {
        Ok(report)
    } else {
        Err(DatasetAuditError::Anomalies(Box::new(report)))
    }
}
