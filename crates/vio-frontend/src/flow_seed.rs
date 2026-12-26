//! Optical-flow starting position from a known relative rotation.

use vio_math::{So3, Vec3};

/// Rotated depths at or below this count as behind the camera.
const MIN_DEPTH: f64 = 1e-9;

/// Starting position for tracking at one pyramid level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowSeed {
    /// Pixel coordinates at the requested level.
    pub pixel: (f64, f64),
    /// False when `pixel` is the unrotated previous position.
    pub used_prior: bool,
}

/// Warps a level-zero pixel of the previous image to its starting position at `level`.
///
/// `intrinsics` is pinhole `(fx, fy, cx, cy)`. Lens distortion is not covered:
/// pass undistorted pixels. The rotation maps a previous-camera bearing into the
/// current camera frame. Level coordinates are level-zero coordinates / 2^`level`.
///
/// The previous position, scaled to `level`, is returned with `used_prior` false
/// when the bearing `((u - cx) / fx, (v - cy) / fy, 1)` rotates to a depth of
/// `1e-9` or less (behind the camera), or when the rotated bearing or its
/// projection is not finite. The previous pixel itself is expected to be finite.
pub fn seed_from_rotation(
    previous: (f64, f64),
    (fx, fy, cx, cy): (f64, f64, f64, f64),
    current_from_previous: So3<f64>,
    level: usize,
) -> FlowSeed {
    let bearing = Vec3::from_rows([[(previous.0 - cx) / fx], [(previous.1 - cy) / fy], [1.0]]);
    let projected = current_from_previous
        .act(&bearing)
        .ok()
        .and_then(|rotated| {
            let [[x], [y], [z]] = rotated.into_rows();
            let pixel = (fx * (x / z) + cx, fy * (y / z) + cy);
            (z > MIN_DEPTH && pixel.0.is_finite() && pixel.1.is_finite()).then_some(pixel)
        });
    let (u, v) = projected.unwrap_or(previous);
    // No image pyramid is deeper than this, so the bound only limits the loop.
    let scale = (0..level.min(128)).fold(1.0, |scale, _| scale * 0.5);
    FlowSeed {
        pixel: (u * scale, v * scale),
        used_prior: projected.is_some(),
    }
}
