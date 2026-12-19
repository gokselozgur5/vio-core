use vio_frontend::fast::{detect_corners, FastCorner};
use vio_frontend::pyramid::GrayImage;

const EMPTY: FastCorner = FastCorner {
    x: 0,
    y: 0,
    score: 0,
};

#[test]
fn detects_wrapping_arcs_of_either_polarity() {
    // Ring positions 12 through 15 followed by 0 through 4.
    let arc = [21, 14, 8, 2, 3, 4, 12, 20, 27];
    for (sample, weakest) in [(180, 160), (20, 40)] {
        let mut pixels = [100; 49];
        for index in arc {
            pixels[index] = sample;
        }
        pixels[arc[4]] = weakest;
        let image = GrayImage::new(&pixels, (7, 7), 7).unwrap();
        let mut output = [EMPTY];
        assert_eq!(detect_corners(image, 59, &mut output), Ok(1));
        assert_eq!(
            output[0],
            FastCorner {
                x: 3,
                y: 3,
                score: 60
            }
        );
        assert_eq!(detect_corners(image, 60, &mut []), Ok(0));

        pixels[arc[8]] = 100;
        let image = GrayImage::new(&pixels, (7, 7), 7).unwrap();
        assert_eq!(detect_corners(image, 0, &mut []), Ok(0));
    }
}

#[test]
fn rejects_flat_patch() {
    let image = GrayImage::new(&[100; 49], (7, 7), 7).unwrap();
    assert_eq!(detect_corners(image, 0, &mut []), Ok(0));
}
