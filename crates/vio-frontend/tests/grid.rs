use vio_frontend::{
    fast::{detect_corners, FastCorner},
    grid::FeatureGrid,
    pyramid::GrayImage,
};

const EMPTY: FastCorner = corner(0, 0, 0);

const fn corner(x: usize, y: usize, score: u8) -> FastCorner {
    FastCorner { x, y, score }
}

#[test]
fn caps_dense_fast_cell_and_retains_sparse_neighbors() {
    let mut pixels = [255; 40 * 35];
    for (x, y, intensity) in [
        (4, 4, 30),
        (10, 4, 0),
        (4, 10, 10),
        (10, 10, 40),
        (20, 4, 60),
        (4, 20, 80),
    ] {
        pixels[y * 40 + x] = intensity;
    }
    let image = GrayImage::new(&pixels, (35, 35), 40).unwrap();
    let mut candidates = [EMPTY; 6];
    let count = detect_corners(image, 100, &mut candidates).unwrap();
    assert_eq!(count, 6);

    let grid = FeatureGrid::new(image, (16, 16)).unwrap();
    let mut output = [EMPTY; 6];
    let count = grid.select(&candidates, 2, &mut output).unwrap();
    assert_eq!(
        &output[..count],
        &[
            corner(10, 4, 255),
            corner(4, 10, 245),
            corner(20, 4, 195),
            corner(4, 20, 175),
        ]
    );
    assert_eq!(&output[count..], &[EMPTY; 2]);
}
