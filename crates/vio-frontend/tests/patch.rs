use vio_frontend::patch::{
    sample_bilinear, sample_intensity, sample_patch, sample_reflected, sample_reflected_intensity,
    PatchError, PatchSample,
};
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

    // Central differences are 0, 3, 0 along x and 0, -5, 0 along y, zero at
    // the edge pixels. At (u, v) = (0.25, 0.5) that gives dx = 0.25 * 3 in the
    // left cells, 0.75 * 3 in the right ones, and dy = 0.5 * -5 everywhere.
    let expected = [(28.25, 0.75), (31.25, 2.25), (23.25, 0.75), (26.25, 2.25)];
    for (sample, (intensity, dx)) in output[..4].iter().zip(expected) {
        assert_eq!(
            *sample,
            PatchSample {
                intensity,
                dx,
                dy: -2.5,
            }
        );
    }
    assert_eq!(output[4], SENTINEL);
}

#[test]
fn differentiates_the_bilinear_surface_at_fractional_coordinates() {
    // I(x, y) = 2 + 3x + 4y + 5xy on this cell. All four pixels are edge
    // pixels of the image, so their central differences are zero.
    let image = GrayImage::new(&[2, 5, 6, 14], (2, 2), 2).unwrap();
    assert_eq!(
        sample_bilinear(image, (0.25, 0.5)),
        Ok(PatchSample {
            intensity: 5.375,
            dx: 0.0,
            dy: 0.0,
        })
    );

    // I(x, y) = x^2 + 10y^2 + xy. Inside the image the central differences are
    // exactly 2x + y and 20y + x, and their blend is exact at (1.25, 1.5).
    let pixels: [u8; 16] = core::array::from_fn(|i| {
        let (x, y) = (i % 4, i / 4);
        (x * x + 10 * y * y + x * y) as u8
    });
    let image = GrayImage::new(&pixels, (4, 4), 4).unwrap();
    assert_eq!(
        sample_bilinear(image, (1.25, 1.5)),
        Ok(PatchSample {
            intensity: 28.625,
            dx: 4.0,
            dy: 31.25,
        })
    );
}

#[test]
fn rejects_incomplete_support_before_writing_any_sample() {
    let image = GrayImage::new(&[0; 9], (3, 3), 3).unwrap();
    let tiny = GrayImage::new(&[0], (1, 1), 1).unwrap();
    let mut output = [SENTINEL; 4];

    for (image, origin, size) in [
        (image, (1.25, 0.5), (2, 2)),
        (image, (0.5, 1.25), (2, 2)),
        (image, (2.0, 0.0), (1, 1)),
        (image, (0.0, 2.0), (1, 1)),
        (image, (-0.25, 0.0), (1, 1)),
        (image, (0.0, -0.25), (1, 1)),
        (image, (f64::MAX, 0.0), (1, 1)),
        (tiny, (0.0, 0.0), (1, 1)),
    ] {
        assert_eq!(
            sample_patch(image, origin, size, &mut output),
            Err(PatchError::IncompleteSupport)
        );
        assert_eq!(output, [SENTINEL; 4]);
    }
}

#[test]
fn rejects_invalid_arguments_without_modifying_output() {
    let image = GrayImage::new(&[0; 9], (3, 3), 3).unwrap();
    let mut output = [SENTINEL; 1];
    for (origin, size, error) in [
        ((f64::NAN, 0.0), (1, 1), PatchError::NonFiniteOrigin),
        ((0.0, f64::INFINITY), (1, 1), PatchError::NonFiniteOrigin),
        (
            (f64::NEG_INFINITY, 0.0),
            (1, 1),
            PatchError::NonFiniteOrigin,
        ),
        ((0.0, 0.0), (0, 1), PatchError::InvalidDimensions),
        ((0.0, 0.0), (1, 0), PatchError::InvalidDimensions),
        ((0.0, 0.0), (usize::MAX, 2), PatchError::SizeOverflow),
        ((0.0, 0.0), (2, 2), PatchError::OutputTooShort),
    ] {
        assert_eq!(sample_patch(image, origin, size, &mut output), Err(error));
        assert_eq!(output, [SENTINEL; 1]);
    }
}

#[test]
fn samples_intensity_alone_with_the_support_of_bilinear_sampling() {
    // Rows of 3x + 7y * y on a 4 by 3 image with one padding byte per row.
    let pixels = [0, 3, 6, 9, 255, 7, 10, 13, 16, 255, 28, 31, 34, 37];
    let image = GrayImage::new(&pixels, (4, 3), 5).unwrap();
    // At y = 1.5 the rows 1 and 2 give 7 and 28, so 17.5 plus 3x.
    assert_eq!(sample_intensity(image, (1.25, 1.5)), Ok(21.25));
    for at in [(0.0, 0.0), (2.75, 0.5), (0.5, 1.75)] {
        let expected = sample_bilinear(image, at).map(|sample| sample.intensity);
        assert_eq!(sample_intensity(image, at), expected, "{at:?}");
    }
    for at in [(3.0, 0.0), (0.0, 2.0), (-0.25, 0.0), (0.0, -0.25)] {
        assert_eq!(
            sample_intensity(image, at),
            Err(PatchError::IncompleteSupport),
            "{at:?}"
        );
    }
    for at in [(f64::NAN, 0.0), (0.0, f64::INFINITY)] {
        assert_eq!(
            sample_intensity(image, at),
            Err(PatchError::NonFiniteOrigin),
            "{at:?}"
        );
    }
}

#[test]
fn reflects_intensity_about_the_edge_pixels() {
    let pixels = [0, 3, 6, 9, 7, 10, 13, 16, 28, 31, 34, 37];
    let image = GrayImage::new(&pixels, (4, 3), 4).unwrap();
    let at = |x, y| sample_reflected_intensity(image, (x, y));
    // Index -1 reads pixel 1, index 4 of four reads 2 and index 3 of three 1.
    assert_eq!(at(-1.0, 0.0), Ok(3.0));
    assert_eq!(at(-0.5, 0.0), Ok(1.5));
    assert_eq!(at(4.0, 0.0), Ok(6.0));
    assert_eq!(at(0.0, 3.0), Ok(7.0));
    // The periods are six along x and four along y.
    assert_eq!(at(6003.0, -4000.0), Ok(9.0));
    assert_eq!(at(-6003.0, 4001.0), Ok(16.0));
    assert!(at(9.9e8, -9.9e8).is_ok());
    for beyond in [(1.1e9, 0.0), (0.0, -1.1e9)] {
        let refused = Err(PatchError::IncompleteSupport);
        assert_eq!(at(beyond.0, beyond.1), refused, "{beyond:?}");
    }
    assert_eq!(at(f64::NAN, 0.0), Err(PatchError::NonFiniteOrigin));
}

#[test]
fn keeps_a_zero_derivative_along_a_one_pixel_axis() {
    let pixels = [5, 9, 20];
    for size in [(1, 3), (3, 1)] {
        let image = GrayImage::new(&pixels, size, size.0).unwrap();
        for along in [-3.5, 0.0, 1.0, 7.5] {
            let at = if size.0 == 1 {
                (2.5, along)
            } else {
                (along, 2.5)
            };
            let sample = sample_reflected(image, at).unwrap();
            let across = if size.0 == 1 { sample.dx } else { sample.dy };
            assert_eq!(across, 0.0, "{size:?} {at:?}");
            assert_eq!(sample_reflected_intensity(image, at), Ok(sample.intensity));
        }
    }
}

#[test]
fn gives_a_pixel_beyond_the_image_no_derivative() {
    // I(x, y) = x^2 + 10y^2 + xy.
    let pixels: [u8; 16] = core::array::from_fn(|i| {
        let (x, y) = (i % 4, i / 4);
        (x * x + 10 * y * y + x * y) as u8
    });
    let image = GrayImage::new(&pixels, (4, 4), 4).unwrap();
    for (at, intensity, dx, dy) in [
        ((-0.5, 1.0), 11.0, 0.0, 10.0),
        ((1.0, -0.5), 6.5, 1.0, 0.0),
        ((3.5, 1.0), 19.0, 0.0, 11.5),
        ((-2.0, -2.0), 48.0, 0.0, 0.0),
    ] {
        let expected = PatchSample { intensity, dx, dy };
        assert_eq!(sample_reflected(image, at), Ok(expected), "{at:?}");
    }
    let at = (1.25, 1.5);
    assert_eq!(sample_reflected(image, at), sample_bilinear(image, at));
}
