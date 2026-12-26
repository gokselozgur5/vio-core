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
/// `VioError::NonFiniteInput`. A host whose result overflows is passed over, and
/// the same error is returned only when no host gives a finite landmark.
pub fn reanchor(
    landmark: &InverseDepthLandmark,
    old_host: &Se3<f64>,
    remaining: &[Se3<f64>],
) -> Result<Reanchor, VioError> {
    // Inversion rejects nonfinite poses, including those after the chosen host.
    old_host.inverse()?;
    for new_host in remaining {
        new_host.inverse()?;
    }
    let mut best: Option<(f64, usize, InverseDepthLandmark)> = None;
    let mut overflow = None;
    for (host, new_host) in remaining.iter().enumerate() {
        let relative = new_host.inverse()?.compose(old_host)?;
        // The target point is scaled by the old inverse depth.
        let [[x], [y], [z]] = match landmark.target_point(&relative) {
            Ok(point) => point.into_rows(),
            Err(VioError::InvalidProjection) => continue,
            Err(error @ VioError::NonFiniteInput) => {
                overflow = Some(error);
                continue;
            }
            Err(error) => return Err(error),
        };
        let [u, v] = [x / z, y / z];
        let moved = match InverseDepthLandmark::new([u, v], landmark.inverse_depth / z) {
            Ok(moved) => moved,
            Err(error @ VioError::NonFiniteInput) => {
                overflow = Some(error);
                continue;
            }
            Err(error) => return Err(error),
        };
        let score = u * u + v * v;
        if !matches!(best, Some((least, ..)) if least <= score) {
            best = Some((score, host, moved));
        }
    }
    match (best, overflow) {
        (Some((_, host, landmark)), _) => Ok(Reanchor::Moved { host, landmark }),
        (None, Some(error)) => Err(error),
        (None, None) => Ok(Reanchor::Retire),
    }
}
