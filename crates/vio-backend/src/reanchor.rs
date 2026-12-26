use vio_math::{Se3, VioError};

use crate::InverseDepthLandmark;

/// Outcome of moving a landmark off a host that is about to be evicted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Reanchor {
    /// The landmark is now anchored in `remaining[host]`.
    Moved {
        host: usize,
        landmark: InverseDepthLandmark,
    },
    /// No remaining host sees the point at positive depth.
    Retire,
}

impl InverseDepthLandmark {
    /// Returns the normalized host coordinates and the inverse Z in the host.
    pub fn bearing_and_inverse_depth(&self) -> ([f64; 2], f64) {
        let [[x], [y], _] = self.ray.into_rows();
        ([x, y], self.inverse_depth)
    }
}

/// Moves a landmark to the host of `remaining` with the best view of it.
///
/// The best view has the smallest squared off-axis tangent among hosts that see
/// the point at positive depth. A tie keeps the lower index.
/// All poses are camera-to-world. A nonfinite pose returns
/// `VioError::NonFiniteInput`. A host whose result overflows, or whose inverse
/// depth underflows to zero, is passed over, and the same error is returned only
/// when such a host exists and no host gives a usable landmark.
pub fn reanchor(
    landmark: &InverseDepthLandmark,
    old_host: &Se3<f64>,
    remaining: &[Se3<f64>],
) -> Result<Reanchor, VioError> {
    // Rotations are finite by construction, so only translations need a check.
    let finite =
        |pose: &Se3<f64>| (pose.trans.into_rows().iter().flatten()).all(|value| value.is_finite());
    if !finite(old_host) || !remaining.iter().all(finite) {
        return Err(VioError::NonFiniteInput);
    }
    let mut best: Option<(f64, usize, InverseDepthLandmark)> = None;
    let mut unusable = false;
    for (host, new_host) in remaining.iter().enumerate() {
        let (score, moved) = match view_from(landmark, old_host, new_host) {
            Ok(view) => view,
            Err(VioError::InvalidProjection) => continue,
            // Overflow, or an inverse depth that underflows to zero.
            Err(VioError::NonFiniteInput | VioError::InvalidParameter) => {
                unusable = true;
                continue;
            }
            Err(error) => return Err(error),
        };
        if !matches!(best, Some((least, ..)) if least <= score) {
            best = Some((score, host, moved));
        }
    }
    match best {
        Some((_, host, landmark)) => Ok(Reanchor::Moved { host, landmark }),
        None if unusable => Err(VioError::NonFiniteInput),
        None => Ok(Reanchor::Retire),
    }
}

/// Returns the squared off-axis tangent and the landmark anchored in `new_host`.
fn view_from(
    landmark: &InverseDepthLandmark,
    old_host: &Se3<f64>,
    new_host: &Se3<f64>,
) -> Result<(f64, InverseDepthLandmark), VioError> {
    let relative = new_host.inverse()?.compose(old_host)?;
    // The target point is scaled by the old inverse depth.
    let [[x], [y], [z]] = landmark.target_point(&relative)?.into_rows();
    let [u, v] = [x / z, y / z];
    let moved = InverseDepthLandmark::new([u, v], landmark.inverse_depth / z)?;
    Ok((u * u + v * v, moved))
}
