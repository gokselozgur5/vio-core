use crate::{RpeError, TimedPose};
use std::ops::Range;
use vio_math::{Se3, So3, Vec3};

/// Samples a strictly time-ordered reference at an evaluation timestamp in ns.
/// Exact measurements take precedence over gaps. An interpolated pose requires
/// a bracket with no overlap with any nonempty half-open recording gap.
pub fn interpolate_ground_truth(
    reference: &[TimedPose],
    gaps: &[Range<i64>],
    timestamp_ns: i64,
) -> Result<Option<TimedPose>, RpeError> {
    if !reference
        .windows(2)
        .all(|pair| pair[0].timestamp_ns < pair[1].timestamp_ns)
    {
        return Err(RpeError::NonMonotonicTimestamp);
    }
    if !reference
        .iter()
        .all(|sample| finite_translation(sample.pose.trans.into_rows()))
    {
        return Err(RpeError::NonFiniteInput);
    }
    let index = match reference.binary_search_by_key(&timestamp_ns, |pose| pose.timestamp_ns) {
        Ok(index) => return Ok(Some(reference[index])),
        Err(index) if index == 0 || index == reference.len() => return Ok(None),
        Err(index) => index,
    };
    let (start, end) = (reference[index - 1], reference[index]);
    if gaps
        .iter()
        .any(|gap| !gap.is_empty() && gap.start < end.timestamp_ns && start.timestamp_ns < gap.end)
    {
        return Ok(None);
    }

    let offset = i128::from(timestamp_ns) - i128::from(start.timestamp_ns);
    let width = i128::from(end.timestamp_ns) - i128::from(start.timestamp_ns);
    let alpha = offset as f64 / width as f64;
    let relative = start.pose.rot.inverse().compose(&end.pose.rot);
    let rot = relative
        .and_then(|relative| {
            let tangent = relative.log().into_rows().map(|[value]| [value * alpha]);
            So3::exp(&Vec3::from_rows(tangent))
        })
        .and_then(|increment| start.pose.rot.compose(&increment))
        .map_err(|_| RpeError::NonFiniteInput)?;
    let a = start.pose.trans.into_rows();
    let b = end.pose.trans.into_rows();
    let trans = Vec3::from_rows(core::array::from_fn(|i| {
        [a[i][0] * (1.0 - alpha) + b[i][0] * alpha]
    }));
    if !finite_translation(trans.into_rows()) {
        return Err(RpeError::NonFiniteInput);
    }
    Ok(Some(TimedPose {
        timestamp_ns,
        pose: Se3 { rot, trans },
    }))
}

fn finite_translation(rows: [[f64; 1]; 3]) -> bool {
    rows.into_iter().flatten().all(f64::is_finite)
}
