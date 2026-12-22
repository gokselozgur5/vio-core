use vio_frontend::{
    fast::FastCorner,
    grid::{FeatureGrid, GridError, MaskedGridError},
    pyramid::GrayImage,
};

const STRONG: FastCorner = FastCorner {
    x: 1,
    y: 1,
    score: 20,
};
const WEAK: FastCorner = FastCorner {
    x: 2,
    y: 1,
    score: 10,
};

#[test]
fn promotes_the_eligible_neighbor_with_a_strided_mask() {
    let image = GrayImage::new(&[0; 6], (3, 2), 3).unwrap();
    let grid = FeatureGrid::new(image, (3, 2)).unwrap();
    let mask = GrayImage::new(&[0, 0, 0, 0, 0, 0, 1, 0], (3, 2), 5).unwrap();
    let candidates = [STRONG, WEAK];
    let mut output = [WEAK];
    assert_eq!(grid.select(&candidates, 1, &mut output), Ok(1));
    assert_eq!(output, [STRONG]);
    assert_eq!(grid.select_masked(&candidates, 1, mask, &mut output), Ok(1));
    assert_eq!(output, [WEAK]);
}

#[test]
fn rejects_a_shape_mismatch_before_writing() {
    let image = GrayImage::new(&[0; 6], (3, 2), 3).unwrap();
    let grid = FeatureGrid::new(image, (3, 2)).unwrap();
    let mask = GrayImage::new(&[0; 3], (3, 1), 3).unwrap();
    let mut output = [WEAK];
    assert_eq!(
        grid.select_masked(&[STRONG], 1, mask, &mut output),
        Err(MaskedGridError::MaskShapeMismatch)
    );
    assert_eq!(output, [WEAK]);
}

#[test]
fn validates_mask_shape_before_output_capacity() {
    let image = GrayImage::new(&[0; 6], (3, 2), 3).unwrap();
    let grid = FeatureGrid::new(image, (3, 2)).unwrap();
    let wrong_shape = GrayImage::new(&[0; 3], (3, 1), 3).unwrap();
    assert_eq!(
        grid.select_masked(&[STRONG], 1, wrong_shape, &mut []),
        Err(MaskedGridError::MaskShapeMismatch)
    );
    assert_eq!(
        grid.select_masked(&[STRONG], 1, image, &mut []),
        Err(MaskedGridError::Selection(GridError::OutputTooShort))
    );
}
