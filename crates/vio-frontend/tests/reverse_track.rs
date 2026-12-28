use vio_frontend::klt::{track, track_forward_backward, KltError};
use vio_frontend::pyramid::{build_pyramid, pyramid_len, GrayImage};

const SIDE: usize = 67;
const SIZE: (usize, usize) = (SIDE, SIDE);

fn rasterize(mut intensity: impl FnMut(f64, f64) -> f64) -> [u8; SIDE * SIDE] {
    core::array::from_fn(|i| intensity((i % SIDE) as f64, (i / SIDE) as f64).round() as u8)
}

fn texture(x: f64, y: f64) -> f64 {
    115.0 + 28.0 * (0.24 * x).sin() + 31.0 * (0.19 * y).cos() + 19.0 * (0.14 * (x + y)).sin()
}

fn pyramid<'a>(pixels: &'a [u8], storage: &'a mut Vec<u8>) -> Vec<GrayImage<'a>> {
    storage.resize(pyramid_len(SIZE, 3).unwrap(), 0);
    let base = GrayImage::new(pixels, SIZE, SIDE).unwrap();
    build_pyramid(base, 3, storage).unwrap().collect()
}

#[test]
fn measures_return_distance_in_level_zero_pixels() {
    let (at, dx, dy) = ((33.2, 31.4), 1.35, -0.65);
    let (before, after) = (
        rasterize(texture),
        rasterize(|x, y| texture(x - dx, y - dy)),
    );
    let (mut before_levels, mut after_levels) = (Vec::new(), Vec::new());
    let reference = pyramid(&before, &mut before_levels);
    let target = pyramid(&after, &mut after_levels);
    let forward = track(&reference, &target, at, at).unwrap();
    let returned = track(&target, &reference, forward, forward).unwrap();
    let expected = (returned.0 - at.0).hypot(returned.1 - at.1);
    assert!(expected > 1e-6 && expected < 0.2);

    let run = |limit| track_forward_backward(&reference, &target, at, at, limit);
    let (position, distance) = run(0.2).unwrap();
    assert!((position.0 - at.0 - dx).abs() < 0.12);
    assert!((position.1 - at.1 - dy).abs() < 0.12);
    assert!((distance - expected).abs() < 1e-9);
    for limit in [expected / 2.0, -1.0, f64::NAN] {
        assert_eq!(run(limit), Err(KltError::Diverged));
    }
}

#[test]
fn rejects_an_occluded_patch_without_a_prediction_and_retains_its_neighbor() {
    let before = rasterize(|x, y| {
        let local_x = if x < 34.0 { x - 21.0 } else { x - 45.0 };
        (35.0 + local_x.powi(2) + (y - 32.0).powi(2)).min(230.0)
    });
    // Both features move two pixels right; a flat edge covers the lower left one.
    let after = rasterize(|x, y| {
        if x < 34.0 && y >= 29.0 {
            60.0
        } else {
            before[y as usize * SIDE + (x as usize).saturating_sub(2)] as f64
        }
    });
    let reference = [GrayImage::new(&before, SIZE, SIDE).unwrap()];
    let target = [GrayImage::new(&after, SIZE, SIDE).unwrap()];
    let (occluded, visible) = ((21.0, 32.0), (45.0, 32.0));

    // Without a prediction the forward pass alone rejects the covered patch.
    assert_eq!(
        track(&reference, &target, occluded, occluded),
        Err(KltError::Diverged)
    );
    for limit in [0.2, 2.0] {
        assert_eq!(
            track_forward_backward(&reference, &target, occluded, occluded, limit),
            Err(KltError::Diverged)
        );
    }
    // With an exact prediction the covered patch passes the tight limit, and
    // its forward position is more than 0.1 px from the true (23, 32).
    let (misplaced, _) =
        track_forward_backward(&reference, &target, occluded, (23.0, 32.0), 0.2).unwrap();
    assert!((misplaced.0 - 23.0).hypot(misplaced.1 - 32.0) > 0.1);
    let (position, distance) =
        track_forward_backward(&reference, &target, visible, visible, 0.2).unwrap();
    assert!((position.0 - 47.0).hypot(position.1 - 32.0) < 0.01);
    assert!(distance < 0.01);
}

/// A round blob at (cx, 32) that saturates at 230.
fn blob(cx: f64) -> [u8; SIDE * SIDE] {
    rasterize(|x, y| (35.0 + (x - cx).powi(2) + (y - 32.0).powi(2)).min(230.0))
}

#[test]
fn keeps_a_large_displacement_with_a_good_prediction() {
    let (before, after) = (blob(25.0), blob(35.0));
    let reference = [GrayImage::new(&before, SIZE, SIDE).unwrap()];
    let target = [GrayImage::new(&after, SIZE, SIDE).unwrap()];
    let origin = (25.0, 32.0);
    let run = |estimate| track_forward_backward(&reference, &target, origin, estimate, 0.2);
    for estimate in [(35.0, 32.0), (34.0, 32.0), (36.5, 31.0)] {
        let (position, distance) = run(estimate).unwrap();
        assert!((position.0 - 35.0).hypot(position.1 - 32.0) < 0.01);
        assert!(distance < 0.01);
    }
    // Without a prediction the displacement is out of reach in one level.
    assert_eq!(run(origin), Err(KltError::Diverged));
}

#[test]
fn keeps_a_border_track_when_the_predicted_backward_start_lacks_support() {
    // The overshooting prediction puts the backward start at x = 3, off support.
    let (before, after) = (blob(4.5), blob(6.5));
    let reference = [GrayImage::new(&before, SIZE, SIDE).unwrap()];
    let target = [GrayImage::new(&after, SIZE, SIDE).unwrap()];
    let (position, distance) =
        track_forward_backward(&reference, &target, (4.5, 32.0), (8.0, 32.0), 0.2).unwrap();
    assert!((position.0 - 6.5).hypot(position.1 - 32.0) < 0.01);
    assert!(distance < 0.01);
}

#[test]
fn applies_the_return_limit_to_a_retried_backward_pass() {
    // The backward pass leaves the support, and so would a clamped start.
    let (before, after) = (blob(4.0), blob(8.0));
    let reference = [GrayImage::new(&before, SIZE, SIDE).unwrap()];
    let target = [GrayImage::new(&after, SIZE, SIDE).unwrap()];
    let run = |limit| track_forward_backward(&reference, &target, (4.0, 32.0), (5.5, 32.0), limit);
    let (_, distance) = run(0.2).unwrap();
    assert!(distance > 0.0);
    assert_eq!(run(distance / 2.0), Err(KltError::Diverged));
}

#[test]
fn does_not_retry_a_backward_pass_that_diverges_with_support() {
    // The reference has twice the contrast, so a backward step is -2 times the
    // error. From x = 29 that is 6 px, above the step limit, with support.
    let (before, after) = (blob(32.0).map(doubled), blob(32.0));
    let reference = [GrayImage::new(&before, SIZE, SIDE).unwrap()];
    let target = [GrayImage::new(&after, SIZE, SIDE).unwrap()];
    let (at, estimate) = ((32.0, 32.0), (35.0, 32.0));
    // A retry from the forward endpoint would return within the limit.
    let forward = track(&reference, &target, at, estimate).unwrap();
    let back = track(&target, &reference, forward, forward).unwrap();
    assert!((back.0 - at.0).hypot(back.1 - at.1) < 0.1);
    assert_eq!(
        track_forward_backward(&reference, &target, at, estimate, 0.2),
        Err(KltError::Diverged)
    );
}

#[test]
fn keeps_a_fast_border_track_when_the_retry_from_the_forward_endpoint_diverges() {
    // The backward start at x = 3.5 lacks support, and x = 12.5 is out of reach.
    let (before, after) = (blob(4.5), blob(12.5));
    let reference = [GrayImage::new(&before, SIZE, SIDE).unwrap()];
    let target = [GrayImage::new(&after, SIZE, SIDE).unwrap()];
    let (position, distance) =
        track_forward_backward(&reference, &target, (4.5, 32.0), (13.5, 32.0), 0.2).unwrap();
    assert!((position.0 - 12.5).hypot(position.1 - 32.0) < 0.01);
    assert!(distance < 0.01);
}

#[test]
fn converges_when_steps_alternate_around_a_pixel_center() {
    // Doubled contrast makes a start 0.04 px off alternate by 0.08 px.
    for center in [32.0, 24.0] {
        let (before, after) = (blob(center), blob(center).map(doubled));
        let reference = [GrayImage::new(&before, SIZE, SIDE).unwrap()];
        let target = [GrayImage::new(&after, SIZE, SIDE).unwrap()];
        let (at, start) = ((center, 32.0), (center + 0.04, 32.0));
        let position = track(&reference, &target, at, start).unwrap();
        assert!((position.0 - center).hypot(position.1 - 32.0) < 0.02);
    }
}

/// Doubles the contrast of a bowl whose values start at 35. Against the bowl,
/// every step is then -2 times the error, so a start off by e alternates by 2e.
fn doubled(pixel: u8) -> u8 {
    pixel.saturating_mul(2) - 48
}

#[test]
fn keeps_the_tight_alternation_bound_at_level_zero() {
    // The steps alternate by 0.15 px: above 0.1 px and below 0.25 px.
    let (before, after) = (blob(32.0), blob(32.0).map(doubled));
    let reference = [GrayImage::new(&before, SIZE, SIDE).unwrap()];
    let target = [GrayImage::new(&after, SIZE, SIDE).unwrap()];
    let (at, start) = ((32.0, 32.0), (32.075, 32.0));
    assert_eq!(
        track(&reference, &target, at, start),
        Err(KltError::Diverged)
    );
}

#[test]
fn rejects_alternation_above_the_step_or_intensity_limit() {
    // The first row alternates by 0.5 px, above the step bound. The second
    // alternates by 0.08 px and exceeds the RMS limit.
    let rows = [
        (blob(32.0), blob(32.0).map(doubled), 32.25),
        (
            blob(32.0),
            blob(32.0).map(|pixel| doubled(pixel) + 25),
            32.04,
        ),
    ];
    for (row, (before, after, start)) in rows.into_iter().enumerate() {
        let reference = [GrayImage::new(&before, SIZE, SIDE).unwrap()];
        let target = [GrayImage::new(&after, SIZE, SIDE).unwrap()];
        assert_eq!(
            track(&reference, &target, (32.0, 32.0), (start, 32.0)),
            Err(KltError::Diverged),
            "row {row}"
        );
    }
}

/// Tracks (32, 32) through two levels that each double the contrast about their
/// own centre, so the start is off by half as much at level one.
fn track_doubled_levels(start: f64) -> Result<(f64, f64), KltError> {
    let fine = blob(32.0);
    let coarse: [u8; 34 * 34] = core::array::from_fn(|i| {
        let (x, y) = ((i % 34) as f64, (i / 34) as f64);
        (35.0 + (x - 16.0).powi(2) + (y - 16.0).powi(2)).min(230.0) as u8
    });
    let (fine_after, coarse_after) = (fine.map(doubled), coarse.map(doubled));
    let level = |pixels, side| GrayImage::new(pixels, (side, side), side).unwrap();
    let reference = [level(&fine[..], SIDE), level(&coarse[..], 34)];
    let target = [level(&fine_after[..], SIDE), level(&coarse_after[..], 34)];
    track(&reference, &target, (32.0, 32.0), (start, 32.0))
}

#[test]
fn takes_the_midpoint_of_a_narrow_alternation_at_a_coarse_level() {
    // At level one the steps alternate by 0.2 px, within its bound of 0.25 px.
    let position = track_doubled_levels(32.2).unwrap();
    assert!((position.0 - 32.0).hypot(position.1 - 32.0) < 0.02);
}

#[test]
fn does_not_take_the_midpoint_of_a_wide_alternation_at_a_coarse_level() {
    // At level one the start is 0.25 px off, so the steps alternate by 0.5 px
    // and the start itself is the last estimate. Level zero then starts 0.5 px
    // off and alternates by 1 px. The midpoint would have ended at the true
    // position.
    assert_eq!(track_doubled_levels(32.5), Err(KltError::Diverged));
}

#[test]
fn counts_more_false_accepts_of_occluded_patches_with_a_prediction() {
    // Synthetic scenes only; the rate on real images is not measured.
    // A flat occluder covers the lower left feature from row `edge` down.
    // From row 36 on it reaches only the last window row or misses the window.
    let before = rasterize(|x, y| {
        let local_x = if x < 34.0 { x - 21.0 } else { x - 45.0 };
        (35.0 + local_x.powi(2) + (y - 32.0).powi(2)).min(230.0)
    });
    let limits = [0.2, 0.5, 0.7, 1.0, 2.0];
    let (mut without, mut with) = ([0; 5], [0; 5]);
    for edge in 27..=35 {
        let after = rasterize(|x, y| {
            if x < 34.0 && y >= f64::from(edge) {
                60.0
            } else {
                before[y as usize * SIDE + (x as usize).saturating_sub(2)] as f64
            }
        });
        let reference = [GrayImage::new(&before, SIZE, SIDE).unwrap()];
        let target = [GrayImage::new(&after, SIZE, SIDE).unwrap()];
        let origin = (21.0, 32.0);
        for (counts, estimate) in [(&mut without, origin), (&mut with, (23.0, 32.0))] {
            for (count, limit) in counts.iter_mut().zip(limits) {
                let result = track_forward_backward(&reference, &target, origin, estimate, limit);
                *count += usize::from(result.is_ok());
            }
        }
    }
    assert_eq!(without, [3, 6, 6, 6, 6]);
    assert_eq!(with, [4, 7, 7, 7, 7]);
    assert!(with.iter().zip(without).all(|(&w, wo)| w >= wo));
    assert!(with.iter().zip(without).any(|(&w, wo)| w > wo));
}

#[test]
fn counts_misplaced_tracks_separately_from_accepted_covered_patches() {
    // Misplaced: accepted with a forward position over 0.1 px from the true one.
    let before = rasterize(|x, y| {
        let local_x = if x < 34.0 { x - 21.0 } else { x - 45.0 };
        (35.0 + local_x.powi(2) + (y - 32.0).powi(2)).min(230.0)
    });
    let limits = [0.2, 0.5, 0.7, 1.0, 2.0];
    let (mut without, mut with) = ([0; 5], [0; 5]);
    for (edge, level) in (27..=36).flat_map(|edge| [(edge, 40.0), (edge, 60.0)]) {
        let after = rasterize(|x, y| {
            if x < 34.0 && y >= f64::from(edge) {
                level
            } else {
                before[y as usize * SIDE + (x as usize).saturating_sub(2)] as f64
            }
        });
        let reference = [GrayImage::new(&before, SIZE, SIDE).unwrap()];
        let target = [GrayImage::new(&after, SIZE, SIDE).unwrap()];
        let origin = (21.0, 32.0);
        for (counts, estimate) in [(&mut without, origin), (&mut with, (23.0, 32.0))] {
            for (count, limit) in counts.iter_mut().zip(limits) {
                let result = track_forward_backward(&reference, &target, origin, estimate, limit);
                let misplaced = result.is_ok_and(|(p, _)| (p.0 - 23.0).hypot(p.1 - 32.0) > 0.1);
                *count += usize::from(misplaced);
            }
        }
    }
    assert_eq!(without, [3, 6, 6, 6, 6]);
    assert_eq!(with, [4, 7, 7, 7, 7]);
}

#[test]
fn admits_the_row_36_track_only_above_its_return_distance() {
    // The occluder reaches only the last window row; no prediction is given.
    let before = rasterize(|x, y| (35.0 + (x - 21.0).powi(2) + (y - 32.0).powi(2)).min(230.0));
    let covered = |level| {
        rasterize(|x, y| {
            if y >= 36.0 {
                level
            } else {
                before[y as usize * SIDE + (x as usize).saturating_sub(2)] as f64
            }
        })
    };
    let reference = [GrayImage::new(&before, SIZE, SIDE).unwrap()];
    let origin = (21.0, 32.0);

    // At gray level 60 the track is not misplaced: within 0.1 px of (23, 32).
    let after = covered(60.0);
    let target = [GrayImage::new(&after, SIZE, SIDE).unwrap()];
    let run = |limit| track_forward_backward(&reference, &target, origin, origin, limit);
    assert_eq!(run(0.02), Err(KltError::Diverged));
    let (position, _) = run(0.1).unwrap();
    assert!((position.0 - 23.0).hypot(position.1 - 32.0) < 0.1);

    // At gray level 40 the forward pass rejects the patch at any limit.
    let after = covered(40.0);
    let target = [GrayImage::new(&after, SIZE, SIDE).unwrap()];
    assert_eq!(
        track(&reference, &target, origin, origin),
        Err(KltError::Diverged)
    );
}
