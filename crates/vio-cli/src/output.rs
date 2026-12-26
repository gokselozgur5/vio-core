use crate::TimedPose;
use std::io::{self, Write};

/// Writes nanoseconds, translation in meters, and the row-major rotation matrix.
///
/// Timestamps must not decrease; equal timestamps are accepted. A pose earlier than
/// the one before it returns [`io::ErrorKind::InvalidInput`] and nothing is written.
/// Translations must be finite; a NaN or infinite value is rejected the same way.
pub fn write_poses(mut output: impl Write, poses: &[TimedPose]) -> io::Result<()> {
    if !poses.is_sorted_by_key(|sample| sample.timestamp_ns) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "timestamp earlier than the previous pose",
        ));
    }
    let mut values = poses
        .iter()
        .flat_map(|sample| sample.pose.trans.into_rows())
        .flatten();
    if let Some(value) = values.find(|value| !value.is_finite()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("non-finite translation value {value}"),
        ));
    }
    writeln!(
        output,
        "timestamp_ns,x_m,y_m,z_m,r00,r01,r02,r10,r11,r12,r20,r21,r22"
    )?;
    for sample in poses {
        write!(output, "{}", sample.timestamp_ns)?;
        let translation = sample.pose.trans.into_rows();
        let rotation = sample.pose.rot.matrix().into_rows();
        for value in translation
            .into_iter()
            .flatten()
            .chain(rotation.into_iter().flatten())
        {
            write!(output, ",{value}")?;
        }
        writeln!(output)?;
    }
    Ok(())
}
