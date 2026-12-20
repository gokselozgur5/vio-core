use vio_frontend::pyramid::GrayImage;
use vio_loop::descriptor::{extract_brief, BriefDescriptor, BriefError};
use vio_math::checked_sin_cos;

fn ramp_pixels() -> Vec<u8> {
    (0..16 * 16)
        .map(|i| (4 * (i % 16) + i / 16) as u8)
        .collect()
}

fn rotate((x, y): (f64, f64), angle: f64) -> (f64, f64) {
    let (sin, cos) = checked_sin_cos(angle).unwrap();
    (x * cos - y * sin, x * sin + y * cos)
}

fn expected_bits(image: GrayImage<'_>, center: (f64, f64), angle: f64) -> u8 {
    const PAIRS: [(f64, f64, f64, f64); 8] = [
        (-3.0, 0.0, 3.0, 0.0),
        (0.0, -3.0, 0.0, 3.0),
        (-2.0, -2.0, 2.0, 2.0),
        (-2.0, 2.0, 2.0, -2.0),
        (-3.0, -1.0, 3.0, 1.0),
        (-1.0, -3.0, 1.0, 3.0),
        (3.0, 0.0, -3.0, 0.0),
        (0.0, 3.0, 0.0, -3.0),
    ];
    let mut bits = 0u8;
    for (index, (ax, ay, bx, by)) in PAIRS.into_iter().enumerate() {
        let first = rotate((ax, ay), angle);
        let second = rotate((bx, by), angle);
        let a = image.row((center.1 + first.1).round() as usize).unwrap()
            [(center.0 + first.0).round() as usize];
        let b = image.row((center.1 + second.1).round() as usize).unwrap()
            [(center.0 + second.0).round() as usize];
        if a < b {
            bits |= 1 << index;
        }
    }
    bits
}

#[test]
fn rotated_patch_matches_known_sample_pair_comparisons() {
    let pixels = ramp_pixels();
    let image = GrayImage::new(&pixels, (16, 16), 16).unwrap();
    let upright = extract_brief(image, (8.0, 8.0), 0.0).unwrap();
    assert_eq!(upright.bytes, [expected_bits(image, (8.0, 8.0), 0.0)]);
    assert_eq!(upright, BriefDescriptor { bytes: [0x3f] });

    let angle = core::f64::consts::FRAC_PI_2;
    let turned = extract_brief(image, (8.0, 8.0), angle).unwrap();
    assert_eq!(turned.bytes, [expected_bits(image, (8.0, 8.0), angle)]);
    assert_eq!(turned, BriefDescriptor { bytes: [0x89] });
    assert_ne!(upright, turned);
}

#[test]
fn rejects_absent_border_support_and_packs_bits_lsb_first() {
    let pixels = ramp_pixels();
    let image = GrayImage::new(&pixels, (16, 16), 16).unwrap();
    assert_eq!(
        extract_brief(image, (2.0, 8.0), 0.0),
        Err(BriefError::IncompleteSupport)
    );
    assert_eq!(
        extract_brief(image, (8.0, 8.0), f64::NAN),
        Err(BriefError::NonFiniteInput)
    );

    let descriptor = extract_brief(image, (8.0, 8.0), 0.0).unwrap();
    assert_eq!(descriptor.bytes[0] & 1, 1);
    assert_eq!(descriptor.bytes[0] & (1 << 6), 0);
    assert_eq!(descriptor.bytes, [0x3f]);
}
