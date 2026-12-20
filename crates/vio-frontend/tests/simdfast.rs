use vio_frontend::corner::{detect_corners, detect_corners_scalar, FastCorner};
use vio_frontend::fast;
use vio_frontend::pyramid::GrayImage;

const EMPTY: FastCorner = FastCorner {
    x: 0,
    y: 0,
    score: 0,
};

fn paint_padded_odd_frame(pixels: &mut [u8], width: usize, height: usize, stride: usize) {
    for y in 0..height {
        for x in 0..width {
            pixels[y * stride + x] = ((x * 17 + y * 31) % 251) as u8;
        }
        for pad in width..stride {
            pixels[y * stride + pad] = 255;
        }
    }
    pixels[4 * stride + 5] = 240;
    pixels[4 * stride + 6] = 240;
    pixels[9 * stride + 14] = 20;
}

#[test]
fn matches_scalar_scores_and_tie_order_on_padded_odd_width_frames() {
    const WIDTH: usize = 21;
    const HEIGHT: usize = 17;
    const STRIDE: usize = 25;
    let mut pixels = [0; STRIDE * HEIGHT];
    paint_padded_odd_frame(&mut pixels, WIDTH, HEIGHT, STRIDE);
    let image = GrayImage::new(&pixels, (WIDTH, HEIGHT), STRIDE).unwrap();

    let mut vector = [EMPTY; 64];
    let mut scalar = [EMPTY; 64];
    let vector_count = detect_corners(image, 12, &mut vector).unwrap();
    let scalar_count = fast::detect_corners(image, 12, &mut scalar).unwrap();
    assert_eq!(vector_count, scalar_count);
    assert_eq!(&vector[..vector_count], &scalar[..scalar_count]);
    assert!(vector_count > 0);
    for corner in &vector[..vector_count] {
        assert_eq!(corner.score, fast::corner_score(image, corner.x, corner.y));
    }
    assert!(vector[..vector_count]
        .windows(2)
        .all(|pair| (pair[0].y, pair[0].x) < (pair[1].y, pair[1].x)));
}

#[test]
fn scalar_fallback_keeps_tail_pixels_in_bounds() {
    const WIDTH: usize = 21;
    const HEIGHT: usize = 15;
    let mut pixels = [90; WIDTH * HEIGHT];
    pixels[7 * WIDTH + 17] = 220;
    pixels[11 * WIDTH + 16] = 10;
    let image = GrayImage::new(&pixels, (WIDTH, HEIGHT), WIDTH).unwrap();

    let mut scalar = [EMPTY; 8];
    let mut vector = [EMPTY; 8];
    let scalar_count = detect_corners_scalar(image, 40, &mut scalar).unwrap();
    let vector_count = detect_corners(image, 40, &mut vector).unwrap();
    assert_eq!(scalar_count, vector_count);
    assert_eq!(&scalar[..scalar_count], &vector[..vector_count]);
    assert!(scalar[..scalar_count]
        .iter()
        .all(|corner| corner.x + 3 < WIDTH && corner.y + 3 < HEIGHT));
}
