use crate::patch::{sample_reflected, sample_reflected_intensity, PatchError, PatchSample};
use crate::pyramid::GrayImage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KltError {
    InvalidPyramid,
    Sampling(PatchError),
    IllConditioned,
    Diverged,
}

const RADIUS: usize = 4;
const SIDE: usize = 2 * RADIUS + 1;
const AREA: usize = SIDE * SIDE;

fn conditioned_determinant(xx: f64, xy: f64, yy: f64) -> Result<f64, KltError> {
    let trace = xx + yy;
    let det = xx * yy - xy * xy;
    // det / trace is a lower bound on the weaker eigenvalue.
    if det <= trace * (0.01 * trace).max(AREA as f64) {
        return Err(KltError::IllConditioned);
    }
    Ok(det)
}

/// Accepts a window whose center lies inside the image, edge pixels included.
fn reaches(image: GrayImage<'_>, (x, y): (f64, f64)) -> Result<(), KltError> {
    if !x.is_finite() || !y.is_finite() {
        return Err(KltError::Sampling(PatchError::NonFiniteOrigin));
    }
    let (width, height) = image.size();
    let inside = |value: f64, size: usize| value >= 0.0 && value <= (size - 1) as f64;
    if inside(x, width) && inside(y, height) {
        Ok(())
    } else {
        Err(KltError::Sampling(PatchError::IncompleteSupport))
    }
}

fn track_level(
    reference: GrayImage<'_>,
    target: GrayImage<'_>,
    (x, y): (f64, f64),
    estimate: &mut (f64, f64),
    max_alternation: f64,
) -> Result<(), KltError> {
    let (mut u, mut v) = *estimate;
    let radius = RADIUS as f64;
    let mut template = [PatchSample {
        intensity: 0.0,
        dx: 0.0,
        dy: 0.0,
    }; AREA];
    reaches(reference, (x, y))?;
    for (index, sample) in template.iter_mut().enumerate() {
        let (i, j) = (
            (index % SIDE) as f64 - radius,
            (index / SIDE) as f64 - radius,
        );
        *sample = sample_reflected(reference, (x + i, y + j)).map_err(KltError::Sampling)?;
    }

    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for sample in &template {
        xx += sample.dx * sample.dx;
        xy += sample.dx * sample.dy;
        yy += sample.dy * sample.dy;
    }
    let det = conditioned_determinant(xx, xy, yy)?;

    let mut previous = (0.0, 0.0);
    for _ in 0..24 {
        reaches(target, (u, v))?;
        let (mut bx, mut by) = (0.0, 0.0);
        let mut squared_error = 0.0;
        for (index, a) in template.iter().enumerate() {
            let i = (index % SIDE) as f64 - radius;
            let j = (index / SIDE) as f64 - radius;
            let b =
                sample_reflected_intensity(target, (u + i, v + j)).map_err(KltError::Sampling)?;
            let residual = a.intensity - b;
            squared_error += residual * residual;
            bx += a.dx * residual;
            by += a.dy * residual;
        }
        let du = (yy * bx - xy * by) / det;
        let dv = (xx * by - xy * bx) / det;
        let step = du * du + dv * dv;
        if !step.is_finite() || step > 4.0 * 4.0 {
            return Err(KltError::Diverged);
        }
        // The target slope jumps at pixel centers, so steps can alternate around one.
        let (su, sv) = (du + previous.0, dv + previous.1);
        let alternates =
            step <= max_alternation * max_alternation && su * su + sv * sv <= 0.001 * 0.001;
        if step <= 0.001 * 0.001 || alternates {
            if alternates {
                *estimate = (u + 0.5 * du, v + 0.5 * dv);
            }
            if squared_error > AREA as f64 * 20.0 * 20.0 {
                return Err(KltError::Diverged);
            }
            return Ok(());
        }
        previous = (du, dv);
        u += du;
        v += dv;
        *estimate = (u, v);
    }
    Err(KltError::Diverged)
}

/// Tracks a feature through paired octaves using a 9 by 9 window per level.
///
/// Supply both pyramids finest first, with the dimensions and centered
/// decimation used by [`crate::pyramid::build_pyramid`]. Positions and the
/// returned target position are in level-zero pixels, with x right and y down.
/// A window is usable while its center lies inside the image of its level, from
/// 0 to the width or height minus one, in the reference and in the target on
/// every iteration. Its pixels beyond the image are read as
/// [`crate::patch::sample_reflected`] describes. A center outside is
/// [`PatchError::IncompleteSupport`]. Each level takes its gradients once, from
/// the reference window, which must have usable gradients in two directions.
/// The texture of the target window is not checked. Each level allows 24
/// iterations, caps individual steps at four pixels, and converges at a step of
/// at most 0.001 pixels if RMS intensity error is at most 20 gray levels.
/// A level above zero never fails a track. If a window center lies outside it,
/// it is skipped, and the estimate that entered it is handed down. After any
/// other failure there, the last estimate that the level reached is handed
/// down. Level zero needs both centers inside and keeps every limit. Use
/// [`track_with_skips`] to learn how many levels were skipped.
/// A step that cancels the previous one to within 0.001 pixels also converges,
/// at the midpoint and under the same intensity limit, if it is at most 0.1
/// pixels at level zero or 0.25 pixels of that level at coarser levels.
///
/// This is a forward pass alone and checks nothing against the reference
/// afterwards. When coarse levels fail on repeated or covered texture it can
/// return a position far from the true one, so callers that keep the result use
/// [`track_forward_backward`].
pub fn track(
    reference: &[GrayImage<'_>],
    target: &[GrayImage<'_>],
    origin: (f64, f64),
    estimate: (f64, f64),
) -> Result<(f64, f64), KltError> {
    track_with_skips(reference, target, origin, estimate).map(|(position, _)| position)
}

/// Like [`track`], and also returns the number of skipped coarse levels.
///
/// A track with a skipped level has a smaller capture range, so check a large
/// motion with [`track_forward_backward`].
pub fn track_with_skips(
    reference: &[GrayImage<'_>],
    target: &[GrayImage<'_>],
    (x, y): (f64, f64),
    (u, v): (f64, f64),
) -> Result<((f64, f64), usize), KltError> {
    let levels = reference.len();
    if levels == 0 || levels != target.len() || levels > usize::BITS as usize {
        return Err(KltError::InvalidPyramid);
    }
    let mut size = reference[0].size();
    for (level, (reference, target)) in reference.iter().zip(target).enumerate() {
        if reference.size() != size || target.size() != size {
            return Err(KltError::InvalidPyramid);
        }
        if size == (1, 1) && level + 1 < levels {
            return Err(KltError::InvalidPyramid);
        }
        size = (size.0.div_ceil(2), size.1.div_ceil(2));
    }

    let scale = (1usize << (levels - 1)) as f64;
    let mut estimate = (u / scale, v / scale);
    let mut skipped = 0;
    for level in (0..levels).rev() {
        let scale = (1usize << level) as f64;
        let entered = estimate;
        match track_level(
            reference[level],
            target[level],
            (x / scale, y / scale),
            &mut estimate,
            if level == 0 { 0.1 } else { 0.25 },
        ) {
            Err(KltError::Sampling(PatchError::IncompleteSupport)) if level > 0 => {
                skipped += 1;
                estimate = entered;
            }
            // A coarse level only supplies the start of the next finer one.
            Err(_) if level > 0 => {}
            result => result?,
        }
        if level > 0 {
            estimate = (2.0 * estimate.0, 2.0 * estimate.1);
        }
    }
    Ok((estimate, skipped))
}

/// Tracks a feature in both directions and checks its return distance.
///
/// The backward pass starts at `forward - (estimate - origin)`, so it uses the
/// caller's motion prediction in reverse; with `estimate == origin` it starts
/// at the forward endpoint. A forward position outside the level-zero image is
/// [`PatchError::IncompleteSupport`]. If the pass from the predicted start has a
/// window center outside level zero, as an overshoot can cause, it is retried
/// from the forward endpoint under the same return limit. If that retry fails
/// too, a third pass starts at the predicted start clamped to where a window
/// lies inside the coarsest level, leaving an axis unchanged if that level is
/// narrower than a window; if it also fails, the retry's error is returned.
/// A pass from the predicted start that skips a coarse level and ends beyond
/// the return limit is also retried from the forward endpoint, under the same
/// limit. If that retry fails, the result is [`KltError::Diverged`].
///
/// Every pass may skip coarse levels as [`track`] does. Returns the forward
/// position and the Euclidean distance between the original and returned
/// positions, both in level-zero pixels.
///
/// A prediction starts the backward pass nearer the origin, and it can let the
/// forward pass converge on a covered patch. Do not reuse a limit tuned without
/// predictions.
///
/// False accepts of a covered patch over nine synthetic occluder offsets, with
/// a 2 pixel motion and an exact prediction:
///
/// | limit (px)         | 0.2 | 0.5 | 0.7 | 1.0 | 2.0 |
/// |--------------------|-----|-----|-----|-----|-----|
/// | without prediction |   3 |   6 |   6 |   6 |   6 |
/// | with prediction    |   4 |   7 |   7 |   7 |   7 |
///
/// The table counts accepted covered patches, not position errors. No accepted
/// position in that sweep was correct: with or without a prediction, each was
/// 0.3 to 1.15 pixels from the true one.
///
/// A limit of 0.2 pixels accepts fewer covered patches than looser limits, but
/// not none. Validate the limit on the target imagery. The rate on real images
/// is not measured.
///
/// Propagates tracking errors from either pass. A return distance above
/// the limit, or a negative or non-finite limit, yields [`KltError::Diverged`].
pub fn track_forward_backward(
    reference: &[GrayImage<'_>],
    target: &[GrayImage<'_>],
    origin: (f64, f64),
    estimate: (f64, f64),
    max_return_distance: f64,
) -> Result<((f64, f64), f64), KltError> {
    if !max_return_distance.is_finite() || max_return_distance < 0.0 {
        return Err(KltError::Diverged);
    }

    let forward = track(reference, target, origin, estimate)?;
    // A forward result outside the image has no window to return from.
    reaches(target[0], forward)?;
    let backward_start = (
        forward.0 - (estimate.0 - origin.0),
        forward.1 - (estimate.1 - origin.1),
    );
    let distance_from_origin = |(x, y): (f64, f64)| {
        let (dx, dy) = (x - origin.0, y - origin.1);
        vio_math::Scalar::sqrt(dx * dx + dy * dy)
    };
    let returned = match track_with_skips(target, reference, forward, backward_start) {
        Err(KltError::Sampling(PatchError::IncompleteSupport)) => {
            track(target, reference, forward, forward).or_else(|error| {
                let levels = reference.len();
                let scale = (1usize << (levels - 1)) as f64;
                let (width, height) = reference[levels - 1].size();
                let clamp = |value: f64, size: usize| {
                    let low = RADIUS as f64 * scale;
                    let high = size.saturating_sub(RADIUS + 1) as f64 * scale - 1e-6;
                    // A skipped coarsest level may be too small for a window.
                    if high < low {
                        value
                    } else {
                        value.clamp(low, high)
                    }
                };
                let start = (
                    clamp(backward_start.0, width),
                    clamp(backward_start.1, height),
                );
                track(target, reference, forward, start).map_err(|_| error)
            })
        }
        // A skipped level can leave the finer ones locked onto a wrong place.
        Ok((position, skipped))
            if skipped > 0 && distance_from_origin(position) > max_return_distance =>
        {
            track(target, reference, forward, forward).or(Ok(position))
        }
        result => result.map(|(position, _)| position),
    }?;
    let distance = distance_from_origin(returned);
    if distance > max_return_distance {
        return Err(KltError::Diverged);
    }
    Ok((forward, distance))
}
