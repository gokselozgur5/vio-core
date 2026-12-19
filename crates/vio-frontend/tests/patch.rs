use vio_frontend::patch::{sample_bilinear, sample_patch, PatchSample};
use vio_frontend::pyramid::GrayImage;

const SENTINEL: PatchSample = PatchSample {
    intensity: -1.0,
    dx: -1.0,
    dy: -1.0,
};

#[test]
fn samples_every_value_and_gradient_on_a_strided_ramp() {
    // I(x, y) = 30 + 3x - 5y, with padding omitted on the final row.
    let pixels = [30, 33, 36, 255, 25, 28, 31, 254, 20, 23, 26];
    let image = GrayImage::new(&pixels, (3, 3), 4).unwrap();
    let mut output = [SENTINEL; 5];

    sample_patch(image, (0.25, 0.5), (2, 2), &mut output).unwrap();

    for (sample, intensity) in output[..4].iter().zip([28.25, 31.25, 23.25, 26.25]) {
        assert_eq!(
            *sample,
            PatchSample {
                intensity,
                dx: 3.0,
                dy: -5.0,
            }
        );
    }
    assert_eq!(output[4], SENTINEL);
}

#[test]
fn differentiates_the_bilinear_surface_at_fractional_coordinates() {
    // I(x, y) = 2 + 3x + 4y + 5xy on this cell.
    let image = GrayImage::new(&[2, 5, 6, 14], (2, 2), 2).unwrap();
    assert_eq!(
        sample_bilinear(image, (0.25, 0.5)),
        Ok(PatchSample {
            intensity: 5.375,
            dx: 5.5,
            dy: 5.25,
        })
    );
}
