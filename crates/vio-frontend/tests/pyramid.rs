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
    {
        let mut pyramid = build_pyramid(image, 4, &mut storage).unwrap();
        for _ in 0..4 {
            let level = pyramid.next().unwrap();
            assert_eq!(level.size(), size);
            for (y, row) in expected.chunks_exact(size.0).enumerate() {
                assert_eq!(level.row(y), Some(row));
            }
            expected = scalar_octave(&expected, size);
            size = (size.0.div_ceil(2), size.1.div_ceil(2));
        }
        assert!(pyramid.next().is_none());
    }
    assert_eq!(&storage[52..], &[239; 3]);
}

#[test]
fn invalid_image_layouts_return_typed_errors() {
    for (size, stride, error) in [
        ((3, 2), 4, PyramidError::InputTooShort),
        ((3, 2), 2, PyramidError::InvalidStride),
        ((0, 1), 0, PyramidError::InvalidDimensions),
        ((1, 2), usize::MAX, PyramidError::SizeOverflow),
        ((1, 3), usize::MAX, PyramidError::SizeOverflow),
    ] {
        assert_eq!(GrayImage::new(&[0; 6], size, stride).unwrap_err(), error);
    }
}

#[test]
fn invalid_pyramid_requests_leave_output_untouched() {
    let image = GrayImage::new(&[7; 9], (3, 3), 3).unwrap();
    let mut storage = [239; 13];
    for (levels, error) in [
        (0, PyramidError::InvalidLevelCount),
        (4, PyramidError::InvalidLevelCount),
        (3, PyramidError::OutputTooShort),
    ] {
        assert_eq!(
            build_pyramid(image, levels, &mut storage).err(),
            Some(error)
        );
        assert_eq!(storage, [239; 13]);
    }
    assert_eq!(
        pyramid_len((usize::MAX, 2), 1),
        Err(PyramidError::SizeOverflow)
    );
    assert_eq!(
        pyramid_len((usize::MAX, 1), 2),
        Err(PyramidError::SizeOverflow)
    );
}

#[test]
fn a_single_column_filters_with_clamped_borders_and_rounds_ties_up() {
    let image = GrayImage::new(&[0, 10, 20, 30, 40], (1, 5), 1).unwrap();
    let mut output = [239; 4];
    let octave = image.downsample(&mut output).unwrap();
    assert_eq!(octave.size(), (1, 3));
    assert_eq!(octave.row(3), None);
    assert_eq!(output, [3, 20, 38, 239]);
}
