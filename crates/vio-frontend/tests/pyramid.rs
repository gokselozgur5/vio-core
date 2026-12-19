use vio_frontend::pyramid::{build_pyramid, pyramid_len, GrayImage, PyramidError};

#[test]
fn skipping_levels_advances_the_packed_storage_cursor() {
    let image = GrayImage::new(&[7; 9], (3, 3), 3).unwrap();
    let mut storage = [0; 14];
    let mut pyramid = build_pyramid(image, 3, &mut storage).unwrap();
    let last = pyramid.nth(2).unwrap();
    assert_eq!(last.size(), (1, 1));
    assert_eq!(last.row(0), Some(&[7][..]));
}
