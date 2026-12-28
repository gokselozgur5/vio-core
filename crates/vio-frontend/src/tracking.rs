//! Keeps the tracks of a table: moves them from one frame to the next and
//! adds new ones from FAST corners.

use crate::fast::{detect_corners, FastCorner, FastError};
use crate::grid::{FeatureGrid, GridError};
use crate::klt::{track_forward_backward, KltError};
use crate::pyramid::GrayImage;
use crate::track_table::{TrackId, TrackTable};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackingError {
    /// The return distance limit is negative or not finite.
    InvalidLimit,
    InvalidPyramid,
}

/// Tracks every live track with the forward-backward check, removes the ones
/// that fail it, ages the table by one frame and returns the number kept.
///
/// An error leaves the table untouched. An empty table returns `Ok(0)`, and
/// the pyramids are then not checked.
pub fn advance_tracks<const N: usize>(
    table: &mut TrackTable<N>,
    reference: &[GrayImage<'_>],
    target: &[GrayImage<'_>],
    max_return_distance: f64,
) -> Result<usize, TrackingError> {
    // The check reports a bad limit as divergence, which would empty the table.
    if !max_return_distance.is_finite() || max_return_distance < 0.0 {
        return Err(TrackingError::InvalidLimit);
    }
    let mut live: [Option<(TrackId, (f64, f64))>; N] = [None; N];
    for (slot, track) in live.iter_mut().zip(table.tracks()) {
        *slot = Some((track.id(), track.position()));
    }
    for (id, at) in live.into_iter().flatten() {
        match track_forward_backward(reference, target, at, at, max_return_distance) {
            // The identity is live and a tracked position is finite.
            Ok((position, _)) => drop(table.observe(id, position)),
            Err(KltError::InvalidPyramid) => return Err(TrackingError::InvalidPyramid),
            Err(_) => drop(table.remove(id)),
        }
    }
    table.advance();
    Ok(table.tracks().count())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectionError {
    Fast(FastError),
    Grid(GridError),
}

/// Starts a track at the strongest FAST corner of every grid cell that holds no
/// live track and returns the number added.
///
/// Corners closer than five pixels to a border are ignored, because the tracker
/// has no support there. `corners` receives every detected corner and
/// `selected` needs [FeatureGrid::output_capacity] entries for a quota of one.
/// Adding stops when the table is full. An error leaves the table untouched.
pub fn detect_tracks<const N: usize>(
    table: &mut TrackTable<N>,
    image: GrayImage<'_>,
    grid: &FeatureGrid,
    threshold: u8,
    corners: &mut [FastCorner],
    selected: &mut [FastCorner],
) -> Result<usize, DetectionError> {
    let found = detect_corners(image, threshold, corners).map_err(DetectionError::Fast)?;
    let (width, height) = image.size();
    let mut supported = 0;
    for i in 0..found {
        let FastCorner { x, y, .. } = corners[i];
        if x >= 5 && y >= 5 && x + 5 < width && y + 5 < height {
            corners[supported] = corners[i];
            supported += 1;
        }
    }
    let chosen = grid.select(&corners[..supported], 1, selected);
    let chosen = chosen.map_err(DetectionError::Grid)?;
    let cell = |x, y| grid.cell_index(x, y).ok();
    let mut added = 0;
    for corner in &selected[..chosen] {
        let target = cell(corner.x, corner.y);
        let occupied = table.tracks().any(|track| {
            let (x, y) = track.position();
            // Rounds to the nearest pixel; `f64::round` needs `std`.
            let pixel = |v: f64| (v > -0.5).then_some((v + 0.5) as usize);
            pixel(x).zip(pixel(y)).and_then(|(x, y)| cell(x, y)) == target
        });
        if occupied {
            continue;
        }
        let position = (corner.x as f64, corner.y as f64);
        if table.insert(position).is_err() {
            break;
        }
        added += 1;
    }
    Ok(added)
}
