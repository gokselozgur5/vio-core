use core::f64::consts::FRAC_PI_2;

use vio_frontend::pyramid::GrayImage;
use vio_loop::descriptor::{extract_brief, patch_orientation, BriefError};

#[test]
fn rotating_an_asymmetric_patch_rotates_its_angle_before_extraction() {
    let center = (5.0, 5.0);
    for (turn, expected) in [0.0, FRAC_PI_2, 2.0 * FRAC_PI_2, -FRAC_PI_2]
        .into_iter()
        .enumerate()
    {
        let pixels: Vec<u8> = (0..121)
            .map(|i| {
                let (x, y) = (i % 11 - 5, i / 11 - 5);
                let (x, y) = [(x, y), (y, -x), (-x, -y), (-y, x)][turn];
                // Cancel the ramp's y moment without changing any BRIEF endpoint.
                let correction = 54 * i32::from((x, y) == (0, 2));
                (100 + 4 * x + y - correction) as u8
            })
            .collect();
        let image = GrayImage::new(&pixels, (11, 11), 11).unwrap();
        let actual = patch_orientation(image, center).unwrap();
        assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
        assert_eq!(extract_brief(image, center, actual).unwrap().bytes, [0x3f]);
    }
}

#[test]
fn an_oblique_ramp_produces_an_oblique_angle() {
    let pixels: Vec<u8> = (0..121).map(|i| (4 * (i % 11) + i / 11) as u8).collect();
    let image = GrayImage::new(&pixels, (11, 11), 11).unwrap();
    let actual = patch_orientation(image, (5.0, 5.0)).unwrap();
    assert!((actual - 1.0_f64.atan2(4.0)).abs() < 1e-12);
}

#[test]
fn zero_moments_ignore_pixels_outside_the_stencil() {
    let mut pixels = [20; 121];
    pixels[8 * 11 + 8] = 255;
    let image = GrayImage::new(&pixels, (11, 11), 11).unwrap();
    assert_eq!(patch_orientation(image, (5.0, 5.0)).unwrap().to_bits(), 0);
    assert_eq!(patch_orientation(image, (4.25, 4.5)).unwrap().to_bits(), 0);
}

#[test]
fn incomplete_bilinear_support_and_non_finite_centers_return_existing_errors() {
    let image = GrayImage::new(&[20; 121], (11, 11), 11).unwrap();
    assert_eq!(patch_orientation(image, (3.0, 3.0)), Ok(0.0));
    assert_eq!(
        patch_orientation(image, (2.5, 3.0)),
        Err(BriefError::IncompleteSupport)
    );
    assert_eq!(
        patch_orientation(image, (7.0, 3.0)),
        Err(BriefError::IncompleteSupport)
    );
    assert_eq!(
        patch_orientation(image, (f64::NAN, 5.0)),
        Err(BriefError::NonFiniteInput)
    );
}
