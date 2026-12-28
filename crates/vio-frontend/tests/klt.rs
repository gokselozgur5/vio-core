use vio_frontend::klt::{track, KltError};
use vio_frontend::patch::PatchError;
use vio_frontend::pyramid::{build_pyramid, pyramid_len, GrayImage};

const SIDE: usize = 67;
const SIZE: (usize, usize) = (SIDE, SIDE);

fn rasterize(mut intensity: impl FnMut(f64, f64) -> f64) -> [u8; SIDE * SIDE] {
    core::array::from_fn(|i| intensity((i % SIDE) as f64, (i / SIDE) as f64).round() as u8)
}

fn texture(x: f64, y: f64) -> f64 {
    115.0 + 28.0 * (0.24 * x).sin() + 31.0 * (0.19 * y).cos() + 19.0 * (0.14 * (x + y)).sin()
}

#[test]
fn recovers_an_independently_sampled_subpixel_translation_at_multiple_depths() {
    let (dx, dy) = (1.35, -0.65);
    let feature = (33.2, 31.4);
    let reference = rasterize(texture);
    let target = rasterize(|x, y| texture(x - dx, y - dy));
    let reference = GrayImage::new(&reference, SIZE, SIDE).unwrap();
    let target = GrayImage::new(&target, SIZE, SIDE).unwrap();
    for depth in 1..=3 {
        let len = pyramid_len(SIZE, depth).unwrap();
        let mut reference_storage = vec![0; len];
        let mut target_storage = vec![0; len];
        let reference: Vec<_> = build_pyramid(reference, depth, &mut reference_storage)
            .unwrap()
            .collect();
        let target: Vec<_> = build_pyramid(target, depth, &mut target_storage)
            .unwrap()
            .collect();
        let (x, y) = track(&reference, &target, feature, feature).unwrap();
        assert!((x - (feature.0 + dx)).abs() < 0.12, "depth {depth}, x={x}");
        assert!((y - (feature.1 + dy)).abs() < 0.12, "depth {depth}, y={y}");
    }
}

#[test]
fn rejects_flat_and_line_only_texture_in_either_image() {
    let textured = rasterize(texture);
    let textured = GrayImage::new(&textured, SIZE, SIDE).unwrap();
    let center = (33.5, 33.5);
    for pixels in [rasterize(|_, _| 60.0), rasterize(|x, _| 2.0 * x)] {
        let weak = GrayImage::new(&pixels, SIZE, SIDE).unwrap();
        // Only the reference window is checked for texture, so a weak target
        // fails by not converging.
        for (reference, target, error) in [
            (weak, textured, KltError::IllConditioned),
            (textured, weak, KltError::Diverged),
        ] {
            assert_eq!(track(&[reference], &[target], center, center), Err(error));
        }
    }
}

#[test]
fn rejects_an_oversized_update_and_a_stationary_photometric_mismatch() {
    let center = (33.5, 33.5);
    for x_ramp in [false, true] {
        let target = rasterize(|x, y| {
            let x_term = if x_ramp {
                2.0 * x
            } else {
                (x - center.0).powi(2)
            };
            (20.0 + x_term + (y - center.1).powi(2)).min(180.0)
        });
        let reference = target.map(|pixel| pixel + 64);
        let reference = GrayImage::new(&reference, SIZE, SIDE).unwrap();
        let target = GrayImage::new(&target, SIZE, SIDE).unwrap();
        assert_eq!(
            track(&[reference], &[target], center, center),
            Err(KltError::Diverged)
        );
    }
}

#[test]
fn tracks_windows_across_the_border_and_refuses_outside_centers() {
    let (dx, dy) = (1.35, -0.65);
    let before = rasterize(texture);
    let after = rasterize(|x, y| texture(x - dx, y - dy));
    let reference = [GrayImage::new(&before, SIZE, SIDE).unwrap()];
    let target = [GrayImage::new(&after, SIZE, SIDE).unwrap()];
    let center = (33.5, 33.5);
    for at in [(3.99, center.1), (center.0, (SIDE - 5) as f64)] {
        let (x, y) = track(&reference, &target, at, at).unwrap();
        assert!((x - (at.0 + dx)).abs() < 0.12, "{at:?}: x={x}");
        assert!((y - (at.1 + dy)).abs() < 0.12, "{at:?}: y={y}");
    }
    for outside in [(-0.5, center.1), (center.0, SIDE as f64 - 0.5)] {
        for (from, to) in [(outside, center), (center, outside)] {
            assert_eq!(
                track(&reference, &target, from, to),
                Err(KltError::Sampling(PatchError::IncompleteSupport))
            );
        }
    }
}

#[test]
fn rejects_non_finite_positions_and_invalid_octave_geometry() {
    let pixels = rasterize(texture);
    let image = GrayImage::new(&pixels, SIZE, SIDE).unwrap();
    let center = (33.5, 33.5);
    for (reference, target) in [((f64::NAN, 0.0), center), (center, (0.0, f64::INFINITY))] {
        assert_eq!(
            track(&[image], &[image], reference, target),
            Err(KltError::Sampling(PatchError::NonFiniteOrigin))
        );
    }
    for (reference, target) in [
        (&[][..], &[][..]),
        (&[image][..], &[][..]),
        (&[image, image][..], &[image, image][..]),
    ] {
        assert_eq!(
            track(reference, target, center, center),
            Err(KltError::InvalidPyramid)
        );
    }
}

#[test]
fn finds_no_texture_in_a_level_one_pixel_wide() {
    let pixels = [7; 16];
    let level = [GrayImage::new(&pixels, (1, 16), 1).unwrap()];
    assert_eq!(
        track(&level, &level, (0.0, 8.0), (0.0, 8.0)),
        Err(KltError::IllConditioned)
    );
}
