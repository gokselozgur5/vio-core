use vio_frontend::{
    fast::{detect_corners, FastCorner},
    grid::{FeatureGrid, GridError},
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

#[test]
fn breaks_ties_by_coordinates_and_assigns_partial_cells() {
    let image = GrayImage::new(&[0; 80], (7, 6), 10).unwrap();
    let grid = FeatureGrid::new(image, (4, 4)).unwrap();
    assert_eq!(grid.cell_index(3, 3), Ok(0));
    assert_eq!(grid.cell_index(4, 3), Ok(1));
    assert_eq!(grid.cell_index(3, 4), Ok(2));
    assert_eq!(grid.cell_index(6, 5), Ok(3));
    let expected = [
        corner(1, 1, 20),
        corner(4, 3, 25),
        corner(3, 4, 30),
        corner(6, 5, 40),
    ];
    let mut candidates = [
        corner(6, 4, 10),
        corner(0, 2, 20),
        expected[3],
        expected[2],
        corner(2, 1, 20),
        expected[1],
        expected[0],
    ];
    for _ in 0..2 {
        let mut output = [EMPTY; 4];
        assert_eq!(grid.select(&candidates, 1, &mut output), Ok(4));
        assert_eq!(output, expected);
        candidates.reverse();
    }
}

#[test]
fn rejects_invalid_inputs_before_writing() {
    let image = GrayImage::new(&[0; 7], (2, 2), 5).unwrap();
    for dimensions in [(0, 1), (1, 0)] {
        assert_eq!(
            FeatureGrid::new(image, dimensions).unwrap_err(),
            GridError::InvalidCellSize
        );
    }
    let grid = FeatureGrid::new(image, (1, 1)).unwrap();
    let valid = [corner(0, 0, 1), corner(1, 1, 2)];
    let mut output = [EMPTY; 2];
    assert_eq!(
        grid.select(&valid, usize::MAX, &mut output),
        Err(GridError::SizeOverflow)
    );
    assert_eq!(
        grid.select(&valid, 1, &mut output[..1]),
        Err(GridError::OutputTooShort)
    );
    for invalid in [corner(2, 0, 3), corner(0, 2, 3)] {
        assert_eq!(
            grid.select(&[valid[0], invalid], 1, &mut output),
            Err(GridError::OutsideImage)
        );
    }
    assert_eq!(grid.select(&valid, 0, &mut output), Ok(0));
    assert_eq!(grid.select(&[], 1, &mut output), Ok(0));
    assert_eq!(output, [EMPTY; 2]);
}
