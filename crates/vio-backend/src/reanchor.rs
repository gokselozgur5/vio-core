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

/// Moves a landmark to the first of `remaining` that sees it at positive depth.
///
/// All poses are camera-to-world. A nonfinite pose or an overflowing result
/// returns `VioError::NonFiniteInput`.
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
    for (host, new_host) in remaining.iter().enumerate() {
        let relative = new_host.inverse()?.compose(old_host)?;
        // The target point is scaled by the old inverse depth.
        let [[x], [y], [z]] = match landmark.target_point(&relative) {
            Ok(point) => point.into_rows(),
            Err(VioError::InvalidProjection) => continue,
            Err(error) => return Err(error),
        };
        let landmark = InverseDepthLandmark::new([x / z, y / z], landmark.inverse_depth / z)?;
        return Ok(Reanchor::Moved { host, landmark });
    }
    Ok(Reanchor::Retire)
}
