use crate::TimedPose;
use std::io::{self, Write};

/// Writes nanoseconds, translation in meters, and the row-major rotation matrix.
pub fn write_poses(mut output: impl Write, poses: &[TimedPose]) -> io::Result<()> {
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
