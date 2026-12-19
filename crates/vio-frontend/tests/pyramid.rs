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

fn scalar_octave(source: &[u8], (width, height): (usize, usize)) -> Vec<u8> {
    let horizontal: Vec<_> = source
        .chunks_exact(width)
        .flat_map(|row| {
            (0..width).map(move |x| {
                u32::from(row[x.saturating_sub(1)])
                    + 2 * u32::from(row[x])
                    + u32::from(row[(x + 1).min(width - 1)])
            })
        })
        .collect();
    let mut next = Vec::new();
    for y in (0..height).step_by(2) {
        let top = y.saturating_sub(1) * width;
        let center = y * width;
        let bottom = (y + 1).min(height - 1) * width;
        for x in (0..width).step_by(2) {
            let sum = horizontal[top + x] + 2 * horizontal[center + x] + horizontal[bottom + x];
            next.push(((sum + 8) / 16) as u8);
        }
    }
    next
}

#[test]
fn odd_strided_gradient_matches_every_reference_level() {
    let mut size = (7, 5);
    let stride = 10;
    let mut input = [255; 47];
    let mut expected = Vec::new();
    for y in 0..size.1 {
        for x in 0..size.0 {
            let value = (17 * x + 9 * y) as u8;
            input[y * stride + x] = value;
            expected.push(value);
        }
    }
    let image = GrayImage::new(&input, size, stride).unwrap();
    let mut storage = [239; 55];
    for level in build_pyramid(image, 4, &mut storage).unwrap() {
        assert_eq!(level.size(), size);
        for (y, row) in expected.chunks_exact(size.0).enumerate() {
            assert_eq!(level.row(y), Some(row));
        }
        expected = scalar_octave(&expected, size);
        size = (size.0.div_ceil(2), size.1.div_ceil(2));
    }
    assert_eq!(&storage[52..], &[239; 3]);
}
