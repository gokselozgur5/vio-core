use core::ops::{Add, Div, Mul, Neg, Sub};

use vio_math::{Matrix, Scalar, Se3, So3, Vec3, VioError};

use crate::Pinhole;

/// Rotations that align two camera views with their common baseline.
///
/// The rectified x axis points from the left camera center to the right one,
/// the z axis is the mean optical axis made orthogonal to x, and y completes
/// the right-handed frame. Both rectified views use these axes.
///
/// The left camera comes first: the right camera center must not have a
/// negative x coordinate in the left frame. A vertical pair, with x equal to
/// zero, is accepted in either order and gives views turned by a quarter turn.
///
/// Roll about the optical axis is not checked, so the caller must supply an
/// upright pair. A right camera mounted upside down is accepted, and its
/// rectified view comes out upside down.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StereoRectification<T: Scalar> {
    rect_from_left: So3<T>,
    rect_from_right: So3<T>,
    baseline: T,
}

impl<T> StereoRectification<T>
where
    T: Scalar + From<f32> + From<u8> + Add<Output = T> + Sub<Output = T>,
    T: Mul<Output = T> + Div<Output = T> + Neg<Output = T>,
{
    /// Derives the rotations from the pose of the right camera in the left frame.
    ///
    /// `left_from_right` maps points as `p_left = rot * p_right + trans`, so
    /// `trans` is the right camera center in left camera coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`VioError::NonFiniteInput`] for a non-finite translation and
    /// [`VioError::InvalidParameter`] for a negative translation x (the pair is
    /// in the wrong order; there is no tolerance), a zero baseline or a mean
    /// optical axis that is zero or parallel to the baseline.
    ///
    /// Roll about the optical axis is not checked and is not an error. The
    /// caller must supply an upright pair.
    pub fn new(left_from_right: &Se3<T>) -> Result<Self, VioError> {
        let baseline = left_from_right.trans.checked_norm()?;
        let trans = left_from_right.trans.into_rows().map(|[v]| v);
        if trans[0] < T::ZERO {
            return Err(VioError::InvalidParameter);
        }
        let x = unit(trans, T::ZERO)?;
        let right = left_from_right.rot.matrix().into_rows();
        let mean = [right[0][2], right[1][2], T::ONE + right[2][2]];
        let floor = T::EPSILON.sqrt();
        let forward = unit(mean, floor)?;
        let y = unit(cross(forward, x), floor)?;
        // A second pass removes the rounding left along x by a shallow cross product.
        let along = y[0] * x[0] + y[1] * x[1] + y[2] * x[2];
        let y = unit(core::array::from_fn(|i| y[i] - along * x[i]), T::ZERO)?;
        let rect_from_left = So3::from_matrix(Matrix::from_rows([x, y, cross(x, y)]))?;
        Ok(Self {
            rect_from_left,
            rect_from_right: rect_from_left.compose(&left_from_right.rot)?,
            baseline,
        })
    }

    /// Returns the rotation from left camera coordinates to rectified coordinates.
    pub fn rect_from_left(&self) -> So3<T> {
        self.rect_from_left
    }

    /// Returns the rotation from right camera coordinates to rectified coordinates.
    pub fn rect_from_right(&self) -> So3<T> {
        self.rect_from_right
    }

    /// Returns the distance between the camera centers in translation units.
    pub fn baseline(&self) -> T {
        self.baseline
    }
}

/// Maps pixels of a stereo pair into two views with one shared pinhole.
///
/// Matching points then have equal rows, and the disparity `left u - right u`
/// equals `fx * baseline / z` for a depth `z` in the rectified left frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RectifiedStereo<T: Scalar> {
    pub left: Pinhole<T>,
    pub right: Pinhole<T>,
    pub rectified: Pinhole<T>,
    pub rotations: StereoRectification<T>,
}

impl<T> RectifiedStereo<T>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    /// Maps a left source pixel to the rectified left view.
    ///
    /// Returns [`VioError::InvalidProjection`] for a ray that does not point
    /// forward after rotation and [`VioError::NonFiniteInput`] for non-finite values.
    pub fn rectify_left(&self, pixel: &[T; 2]) -> Result<[T; 2], VioError> {
        let ray = self.left.unproject(pixel)?;
        let rotated = self.rotations.rect_from_left.act(&ray)?;
        self.rectified.project(&rotated)
    }

    /// Maps a right source pixel to the rectified right view.
    /// Returns the same errors as [`Self::rectify_left`].
    pub fn rectify_right(&self, pixel: &[T; 2]) -> Result<[T; 2], VioError> {
        let ray = self.right.unproject(pixel)?;
        let rotated = self.rotations.rect_from_right.act(&ray)?;
        self.rectified.project(&rotated)
    }
}

// Rejects vectors whose length does not exceed `floor`, including zero.
fn unit<T>(v: [T; 3], floor: T) -> Result<[T; 3], VioError>
where
    T: Scalar + Add<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let norm = Vec3::from_rows([[v[0]], [v[1]], [v[2]]]).checked_norm()?;
    if norm <= floor {
        return Err(VioError::InvalidParameter);
    }
    Ok(v.map(|c| c / norm))
}

fn cross<T>(a: [T; 3], b: [T; 3]) -> [T; 3]
where
    T: Copy + Sub<Output = T> + Mul<Output = T>,
{
    core::array::from_fn(|i| {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        a[j] * b[k] - a[k] * b[j]
    })
}
