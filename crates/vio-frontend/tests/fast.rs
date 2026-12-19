use vio_frontend::fast::{detect_corners, FastCorner, FastError};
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

#[test]
fn prefers_stronger_neighbors_then_earlier_rows_and_columns() {
    for (other_x, other_y) in [(5, 3), (3, 4)] {
        let mut pixels = [0; 81];
        pixels[3 * 9 + 4] = 200;
        for contrast in [200, 201] {
            pixels[other_y * 9 + other_x] = contrast;
            let image = GrayImage::new(&pixels, (9, 9), 9).unwrap();
            let mut output = [EMPTY; 2];
            let (x, y) = if contrast == 200 {
                (4, 3)
            } else {
                (other_x, other_y)
            };
            assert_eq!(detect_corners(image, 100, &mut output), Ok(1));
            assert_eq!(
                output,
                [
                    FastCorner {
                        x,
                        y,
                        score: contrast
                    },
                    EMPTY
                ]
            );
        }
    }
}

#[test]
fn rejects_centers_without_a_complete_ring_and_ignores_padding() {
    // All visible pixels are flat except for a bright pixel on the left edge.
    let pixels = [
        0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0,
        0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0,
    ];
    for size in [(7, 7), (6, 7), (7, 6), (1, 1)] {
        let image = GrayImage::new(&pixels, size, 8).unwrap();
        assert_eq!(detect_corners(image, 0, &mut []), Ok(0));
    }
}

#[test]
fn checks_capacity_after_suppression_and_preserves_written_prefix() {
    let mut pixels = [0; 70];
    pixels[3 * 10 + 3] = 200;
    pixels[3 * 10 + 4] = 200;
    pixels[3 * 10 + 6] = 210;
    let image = GrayImage::new(&pixels, (10, 7), 10).unwrap();
    let first = FastCorner {
        x: 3,
        y: 3,
        score: 200,
    };
    let last = FastCorner {
        x: 6,
        y: 3,
        score: 210,
    };
    let mut short = [EMPTY];
    assert_eq!(
        detect_corners(image, 100, &mut short),
        Err(FastError::OutputTooShort)
    );
    assert_eq!(short, [first]);

    let mut exact = [EMPTY; 2];
    assert_eq!(detect_corners(image, 100, &mut exact), Ok(2));
    assert_eq!(exact, [first, last]);
}
