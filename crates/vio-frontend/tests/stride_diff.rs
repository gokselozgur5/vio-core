use vio_frontend::corner::{detect_corners, detect_corners_scalar, FastCorner};
use vio_frontend::pyramid::GrayImage;

const SCORE_TOLERANCE: u8 = 0;
const PAD: u8 = 0xA5;
const EMPTY: FastCorner = FastCorner {
    x: 0,
    y: 0,
    score: 0,
};
const FAST_THRESHOLD: u8 = 12;
const FAST_W: usize = 21;
const FAST_H: usize = 17;
const FAST_LAYOUTS: [(usize, usize); 4] = [(0, 21), (1, 22), (3, 25), (7, 29)];
const RING: [(isize, isize); 16] = [
    (0, -3),
    (1, -3),
    (2, -2),
    (3, -1),
    (3, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 3),
    (-1, 3),
    (-2, 2),
    (-3, 1),
    (-3, 0),
    (-3, -1),
    (-2, -2),
    (-1, -3),
];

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

fn independent_score(crop: &[u8], width: usize, height: usize, x: usize, y: usize) -> u8 {
    if !(3..width.saturating_sub(3)).contains(&x) || !(3..height.saturating_sub(3)).contains(&y) {
        return 0;
    }
    let center = crop[y * width + x];
    let mut ring = [0; 24];
    for (sample, (dx, dy)) in ring.iter_mut().take(16).zip(RING) {
        *sample = crop[y.wrapping_add_signed(dy) * width + x.wrapping_add_signed(dx)];
    }
    let (samples, wrap) = ring.split_at_mut(16);
    wrap.copy_from_slice(&samples[..8]);
    let mut score = 0;
    for arc in ring.windows(9) {
        let (mut darkest, mut brightest) = (u8::MAX, u8::MIN);
        for &sample in arc {
            darkest = darkest.min(sample);
            brightest = brightest.max(sample);
        }
        score = score.max(darkest.saturating_sub(center));
        score = score.max(center.saturating_sub(brightest));
    }
    score
}

fn independent_corners(
    crop: &[u8],
    width: usize,
    height: usize,
    threshold: u8,
) -> ([FastCorner; 64], usize) {
    let mut output = [EMPTY; 64];
    let mut count = 0;
    for y in 3..height.saturating_sub(3) {
        for x in 3..width.saturating_sub(3) {
            let score = independent_score(crop, width, height, x, y);
            if score <= threshold {
                continue;
            }
            let suppressed = (y - 1..=y + 1).any(|ny| {
                (x - 1..=x + 1).any(|nx| {
                    let neighbor = independent_score(crop, width, height, nx, ny);
                    neighbor > score || (neighbor == score && (ny, nx) < (y, x))
                })
            });
            if !suppressed {
                output[count] = FastCorner { x, y, score };
                count += 1;
            }
        }
    }
    (output, count)
}

fn scores_match(actual: u8, expected: u8) -> bool {
    actual.abs_diff(expected) == SCORE_TOLERANCE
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
    assert_eq!(independent_score(&crop, FAST_W, FAST_H, 6, 4), 34);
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

#[test]
fn packed_scalar_corners_match_the_independent_crop_result() {
    let mut crop = [0; FAST_W * FAST_H];
    paint_fast_crop(&mut crop);
    let (expected, expected_count) = independent_corners(&crop, FAST_W, FAST_H, FAST_THRESHOLD);
    assert!(expected_count > 0);
    let packed = GrayImage::new(&crop, (FAST_W, FAST_H), FAST_W).unwrap();
    let mut scalar = [EMPTY; 64];
    let count = detect_corners_scalar(packed, FAST_THRESHOLD, &mut scalar).unwrap();
    assert_eq!(count, expected_count);
    assert_eq!(&scalar[..count], &expected[..expected_count]);
}

#[test]
fn replay_identical_crops_at_several_offsets_and_strides() {
    let mut crop = [0; FAST_W * FAST_H];
    paint_fast_crop(&mut crop);
    let (expected, expected_count) = independent_corners(&crop, FAST_W, FAST_H, FAST_THRESHOLD);
    assert!(expected_count > 0);
    for (base, stride) in FAST_LAYOUTS {
        let mut buffer = [0; 7 + FAST_H * 29];
        place_crop(&mut buffer, &crop, FAST_W, FAST_H, base, stride);
        let image = view(&buffer, FAST_W, FAST_H, base, stride);
        let mut vector = [EMPTY; 64];
        let mut scalar = [EMPTY; 64];
        let vector_count = detect_corners(image, FAST_THRESHOLD, &mut vector).unwrap();
        let scalar_count = detect_corners_scalar(image, FAST_THRESHOLD, &mut scalar).unwrap();
        assert_eq!(vector_count, expected_count);
        assert_eq!(scalar_count, expected_count);
        for index in 0..expected_count {
            assert_eq!(
                (vector[index].x, vector[index].y),
                (expected[index].x, expected[index].y)
            );
            assert!(scores_match(vector[index].score, expected[index].score));
            assert!(scores_match(scalar[index].score, expected[index].score));
        }
        assert!(padding_untouched(&buffer, FAST_W, FAST_H, base, stride));
    }
}
