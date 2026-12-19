use std::str::{FromStr, SplitWhitespace};
use vio_imu::MotionSample;
use vio_math::Vec3;

/// A malformed field in a replay input record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordError {
    MissingField,
    InvalidNumber,
    ExtraField,
}

fn number<T: FromStr>(fields: &mut SplitWhitespace<'_>) -> Result<T, RecordError> {
    fields
        .next()
        .ok_or(RecordError::MissingField)?
        .parse()
        .map_err(|_| RecordError::InvalidNumber)
}

fn vector(fields: &mut SplitWhitespace<'_>) -> Result<Vec3<f64>, RecordError> {
    Ok(Vec3::from_rows([
        [number(fields)?],
        [number(fields)?],
        [number(fields)?],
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
