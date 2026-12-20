use vio_frontend::pyramid::GrayImage;

const PAD: u8 = 0xA5;
const FAST_W: usize = 21;
const FAST_H: usize = 17;
const FAST_LAYOUTS: [(usize, usize); 4] = [(0, 21), (1, 22), (3, 25), (7, 29)];

fn paint_fast_crop(crop: &mut [u8]) {
    for y in 0..FAST_H {
        for x in 0..FAST_W {
            crop[y * FAST_W + x] = ((x * 17 + y * 31) % 251) as u8;
        }
    }
    crop[4 * FAST_W + 5] = 240;
    crop[4 * FAST_W + 6] = 240;
    crop[9 * FAST_W + 14] = 20;
}

fn view(buffer: &[u8], width: usize, height: usize, base: usize, stride: usize) -> GrayImage<'_> {
    GrayImage::new(&buffer[base..], (width, height), stride).unwrap()
}

fn place_crop(
    buffer: &mut [u8],
    crop: &[u8],
    width: usize,
    height: usize,
    base: usize,
    stride: usize,
) {
    buffer.fill(PAD);
    for y in 0..height {
        let src = y * width;
        let dst = base + y * stride;
        buffer[dst..dst + width].copy_from_slice(&crop[src..src + width]);
    }
}

fn padding_untouched(
    buffer: &[u8],
    width: usize,
    height: usize,
    base: usize,
    stride: usize,
) -> bool {
    if buffer[..base].iter().any(|&byte| byte != PAD) {
        return false;
    }
    (0..height).all(|y| {
        let row = base + y * stride;
        buffer[row + width..row + stride]
            .iter()
            .all(|&byte| byte == PAD)
    })
}

#[test]
fn placed_crops_leave_prefix_and_row_padding_untouched() {
    let crop = [7; FAST_W * FAST_H];
    for (base, stride) in FAST_LAYOUTS {
        let mut buffer = [0; 7 + FAST_H * 29];
        place_crop(&mut buffer, &crop, FAST_W, FAST_H, base, stride);
        assert!(padding_untouched(&buffer, FAST_W, FAST_H, base, stride));
        assert_eq!(&buffer[base..base + FAST_W], &crop[..FAST_W]);
    }
}

#[test]
fn replay_identical_cropped_bytes_at_several_offsets_and_strides() {
    let mut crop = [0; FAST_W * FAST_H];
    paint_fast_crop(&mut crop);
    for (base, stride) in FAST_LAYOUTS {
        let mut buffer = [0; 7 + FAST_H * 29];
        place_crop(&mut buffer, &crop, FAST_W, FAST_H, base, stride);
        let image = view(&buffer, FAST_W, FAST_H, base, stride);
        for y in 0..FAST_H {
            assert_eq!(image.row(y).unwrap(), &crop[y * FAST_W..(y + 1) * FAST_W]);
        }
        assert!(padding_untouched(&buffer, FAST_W, FAST_H, base, stride));
    }
}
