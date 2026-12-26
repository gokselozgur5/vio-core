use std::str::{FromStr, SplitWhitespace};
use vio_imu::MotionSample;
use vio_math::Vec3;

/// A malformed field in a replay input record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordError {
    MissingField,
    InvalidNumber,
    /// A number that is NaN, infinite, or too large for `f64`.
    NonFiniteInput,
    ExtraField,
    Image(vio_frontend::pyramid::PyramidError),
    PixelCount,
    UnknownRecord,
}

fn number<T: FromStr>(fields: &mut SplitWhitespace<'_>) -> Result<T, RecordError> {
    fields
        .next()
        .ok_or(RecordError::MissingField)?
        .parse()
        .map_err(|_| RecordError::InvalidNumber)
}

fn finite(fields: &mut SplitWhitespace<'_>) -> Result<f64, RecordError> {
    let value: f64 = number(fields)?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(RecordError::NonFiniteInput)
    }
}

fn vector(fields: &mut SplitWhitespace<'_>) -> Result<Vec3<f64>, RecordError> {
    Ok(Vec3::from_rows([
        [finite(fields)?],
        [finite(fields)?],
        [finite(fields)?],
    ]))
}

/// Parses an IMU record payload as nanoseconds, three angular rates in rad/s,
/// and three specific-force components in m/s² in body XYZ order.
pub fn parse_imu(payload: &str) -> Result<MotionSample<f64>, RecordError> {
    let mut fields = payload.split_whitespace();
    let timestamp_ns = number(&mut fields)?;
    let angular_velocity = vector(&mut fields)?;
    let acceleration = vector(&mut fields)?;
    if fields.next().is_some() {
        return Err(RecordError::ExtraField);
    }
    Ok(MotionSample {
        timestamp_ns,
        angular_velocity,
        acceleration,
    })
}

/// A tightly packed grayscale frame read from a replay record.
#[derive(Debug)]
pub struct FrameRecord {
    timestamp_ns: i64,
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

impl FrameRecord {
    pub fn as_frame(&self) -> Result<crate::Frame<'_>, RecordError> {
        let size = (self.width, self.height);
        let image = vio_frontend::pyramid::GrayImage::new(&self.pixels, size, self.width)
            .map_err(RecordError::Image)?;
        if self.width.checked_mul(self.height) != Some(self.pixels.len()) {
            return Err(RecordError::PixelCount);
        }
        Ok(crate::Frame {
            timestamp_ns: self.timestamp_ns,
            image,
        })
    }
}

/// Parses nanoseconds, width, height, then decimal grayscale bytes in row order.
pub fn parse_frame(payload: &str) -> Result<FrameRecord, RecordError> {
    let mut fields = payload.split_whitespace();
    let timestamp_ns = number(&mut fields)?;
    let width = number(&mut fields)?;
    let height = number(&mut fields)?;
    let pixels = fields
        .map(str::parse)
        .collect::<Result<_, _>>()
        .map_err(|_| RecordError::InvalidNumber)?;
    Ok(FrameRecord {
        timestamp_ns,
        width,
        height,
        pixels,
    })
}
