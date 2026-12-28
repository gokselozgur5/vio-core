use std::io::{self, Write};

/// Alignment recorded with a sequence summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Alignment {
    Se3,
    Sim3,
}

impl Alignment {
    /// Stable label written to CSV and JSON records.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Se3 => "se3",
            Self::Sim3 => "sim3",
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

/// Why a metrics record could not be written or read.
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

fn finite_non_negative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

/// A rigid fit holds scale at one; a similarity fit needs a finite positive scale.
fn valid_scale(alignment: Alignment, scale: f64) -> bool {
    match alignment {
        Alignment::Se3 => scale == 1.0,
        Alignment::Sim3 => scale.is_finite() && scale > 0.0,
    }
}

/// Rejects empty names, a zero match count, an RPE interval that is not
/// positive, non-finite or negative errors, and a scale that the alignment
/// cannot produce.
pub fn validate_metrics(record: &SequenceMetrics) -> Result<(), MetricsError> {
    if record.sequence.is_empty() {
        return Err(MetricsError::EmptySequence);
    }
    if record.matched == 0 || record.rpe_interval_ns <= 0 {
        return Err(MetricsError::InvalidValue);
    }
    if !valid_scale(record.alignment, record.scale) {
        return Err(MetricsError::InvalidValue);
    }
    if [
        record.ate_rmse_m,
        record.rpe_translation_rmse_m,
        record.rpe_rotation_rmse_rad,
    ]
    .into_iter()
    .all(finite_non_negative)
    {
        Ok(())
    } else {
        Err(MetricsError::InvalidValue)
    }
}

const CSV_HEADER: &str = "sequence,matched,discarded,skipped,alignment,scale,translation_unit,rotation_unit,ate_rmse_m,rpe_translation_rmse_m,rpe_rotation_rmse_rad,rpe_interval_ns";

fn csv_field(value: &str) -> String {
    if value
        .bytes()
        .any(|byte| matches!(byte, b',' | b'"' | b'\n' | b'\r'))
    {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

fn csv_row(record: &SequenceMetrics) -> String {
    format!(
        "{},{},{},{},{},{},m,rad,{},{},{},{}",
        csv_field(&record.sequence),
        record.matched,
        record.discarded,
        record.skipped,
        record.alignment.as_str(),
        record.scale,
        record.ate_rmse_m,
        record.rpe_translation_rmse_m,
        record.rpe_rotation_rmse_rad,
        record.rpe_interval_ns
    )
}

fn csv_document(records: &[SequenceMetrics]) -> Result<String, MetricsError> {
    let mut out = String::from(CSV_HEADER);
    out.push('\n');
    for record in records {
        validate_metrics(record)?;
        out.push_str(&csv_row(record));
        out.push('\n');
    }
    Ok(out)
}

fn csv_number<T: std::str::FromStr>(text: &str) -> Result<T, MetricsError> {
    text.parse().map_err(|_| MetricsError::InvalidValue)
}

/// Reads one field. Returns it, whether it ended its record, and the text left.
fn csv_next(text: &str) -> Option<(String, bool, &str)> {
    let mut field = String::new();
    let mut rest = text;
    let quoted = text.strip_prefix('"');
    if let Some(mut inside) = quoted {
        loop {
            let (part, after) = inside.split_once('"')?;
            field.push_str(part);
            let Some(more) = after.strip_prefix('"') else {
                rest = after;
                break;
            };
            field.push('"');
            inside = more;
        }
    }
    let end = rest.find([',', '\n'])?;
    if quoted.is_some() && end != 0 {
        return None;
    }
    // `csv_field` quotes these, so a bare one means the row was damaged.
    if quoted.is_none() && rest[..end].contains(['"', '\r']) {
        return None;
    }
    field.push_str(&rest[..end]);
    Some((field, rest[end..].starts_with('\n'), &rest[end + 1..]))
}

fn csv_record(fields: &[String]) -> Result<SequenceMetrics, MetricsError> {
    let [sequence, matched, discarded, skipped, alignment, scale, translation, rotation, ate, rpe_m, rpe_rad, interval] =
        fields
    else {
        return Err(MetricsError::InvalidValue);
    };
    if translation != "m" || rotation != "rad" {
        return Err(MetricsError::InvalidValue);
    }
    let record = SequenceMetrics {
        sequence: sequence.to_string(),
        matched: csv_number(matched)?,
        discarded: csv_number(discarded)?,
        skipped: csv_number(skipped)?,
        alignment: match alignment.as_str() {
            "se3" => Alignment::Se3,
            "sim3" => Alignment::Sim3,
            _ => return Err(MetricsError::InvalidValue),
        },
        scale: csv_number(scale)?,
        ate_rmse_m: csv_number(ate)?,
        rpe_translation_rmse_m: csv_number(rpe_m)?,
        rpe_rotation_rmse_rad: csv_number(rpe_rad)?,
        rpe_interval_ns: csv_number(interval)?,
    };
    validate_metrics(&record)?;
    Ok(record)
}

/// Reads a document written by `write_metrics_csv` and validates every record.
pub fn read_metrics_csv(text: &str) -> Result<Vec<SequenceMetrics>, MetricsError> {
    let body = text
        .strip_prefix(CSV_HEADER)
        .and_then(|rest| rest.strip_prefix('\n'))
        .ok_or(MetricsError::InvalidValue)?;
    let mut records = Vec::new();
    let mut fields = Vec::new();
    let mut rest = body;
    while !rest.is_empty() {
        let (field, ends_record, after) = csv_next(rest).ok_or(MetricsError::InvalidValue)?;
        fields.push(field);
        rest = after;
        if ends_record {
            records.push(csv_record(&fields)?);
            fields.clear();
        }
    }
    if !fields.is_empty() {
        return Err(MetricsError::InvalidValue);
    }
    Ok(records)
}

fn json_string(value: &str) -> String {
    let mut out = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_object(record: &SequenceMetrics) -> String {
    format!(
        "{{\"sequence\":{},\"matched\":{},\"discarded\":{},\"skipped\":{},\"alignment\":{},\"scale\":{},\"translation_unit\":\"m\",\"rotation_unit\":\"rad\",\"ate_rmse_m\":{},\"rpe_translation_rmse_m\":{},\"rpe_rotation_rmse_rad\":{},\"rpe_interval_ns\":{}}}",
        json_string(&record.sequence),
        record.matched,
        record.discarded,
        record.skipped,
        json_string(record.alignment.as_str()),
        record.scale,
        record.ate_rmse_m,
        record.rpe_translation_rmse_m,
        record.rpe_rotation_rmse_rad,
        record.rpe_interval_ns
    )
}

fn json_document(records: &[SequenceMetrics]) -> Result<String, MetricsError> {
    let mut out = String::from("[");
    for (index, record) in records.iter().enumerate() {
        validate_metrics(record)?;
        if index > 0 {
            out.push(',');
        }
        out.push_str(&json_object(record));
    }
    out.push_str("]\n");
    Ok(out)
}

fn write_document(mut output: impl Write, document: String) -> Result<(), MetricsError> {
    output.write_all(document.as_bytes())?;
    output.flush()?;
    Ok(())
}

/// Writes one CSV header and one row per sequence after validating every record.
pub fn write_metrics_csv(
    output: impl Write,
    records: &[SequenceMetrics],
) -> Result<(), MetricsError> {
    write_document(output, csv_document(records)?)
}

/// Writes a JSON array of sequence objects after validating every record.
pub fn write_metrics_json(
    output: impl Write,
    records: &[SequenceMetrics],
) -> Result<(), MetricsError> {
    write_document(output, json_document(records)?)
}
