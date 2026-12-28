use vio_frontend::corner::{detect_corners, detect_corners_scalar, FastCorner};
use vio_frontend::klt;
use vio_frontend::pyramid::GrayImage;
use vio_frontend::track;

const SCORE_TOLERANCE: u8 = 0;
const TRACK_AGREE_TOLERANCE: f64 = 1e-6;
// The error of one feature depends on its position on the 8-bit texture. Over
// 324 positions it is 0.025 to 0.032 px RMS for shifts such as SHIFT, so a
// tighter bound would only hold at chosen positions.
const TRACK_RECOVERY_TOLERANCE: f64 = 0.03;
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
const KLT_W: usize = 24;
const KLT_H: usize = 24;
const KLT_LAYOUTS: [(usize, usize); 4] = [(0, 24), (2, 27), (5, 31), (1, 25)];
const FEATURE: (f64, f64) = (11.2, 12.4);
const SHIFT: (f64, f64) = (1.0, -0.5);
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

fn texture(x: f64, y: f64) -> f64 {
    115.0 + 28.0 * (0.24 * x).sin() + 31.0 * (0.19 * y).cos() + 19.0 * (0.14 * (x + y)).sin()
}

fn paint_klt_crop(crop: &mut [u8], dx: f64, dy: f64) {
    for y in 0..KLT_H {
        for x in 0..KLT_W {
            crop[y * KLT_W + x] = texture(x as f64 - dx, y as f64 - dy).round() as u8;
        }
    }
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

fn tracks_agree(actual: (f64, f64), expected: (f64, f64)) -> bool {
    (actual.0 - expected.0).abs() <= TRACK_AGREE_TOLERANCE
        && (actual.1 - expected.1).abs() <= TRACK_AGREE_TOLERANCE
}

fn tracks_recover(actual: (f64, f64), expected: (f64, f64)) -> bool {
    (actual.0 - expected.0).abs() <= TRACK_RECOVERY_TOLERANCE
        && (actual.1 - expected.1).abs() <= TRACK_RECOVERY_TOLERANCE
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

#[test]
fn packed_tracks_recover_the_independent_shift() {
    let mut reference_crop = [0; KLT_W * KLT_H];
    let mut target_crop = [0; KLT_W * KLT_H];
    paint_klt_crop(&mut reference_crop, 0.0, 0.0);
    paint_klt_crop(&mut target_crop, SHIFT.0, SHIFT.1);
    let expected = (FEATURE.0 + SHIFT.0, FEATURE.1 + SHIFT.1);
    let reference = GrayImage::new(&reference_crop, (KLT_W, KLT_H), KLT_W).unwrap();
    let target = GrayImage::new(&target_crop, (KLT_W, KLT_H), KLT_W).unwrap();
    let vector = track::track(&[reference], &[target], FEATURE, FEATURE).unwrap();
    let scalar = klt::track(&[reference], &[target], FEATURE, FEATURE).unwrap();
    assert!(tracks_recover(vector, expected));
    assert!(tracks_recover(scalar, expected));
    assert!(tracks_agree(vector, scalar));
}

#[test]
fn retained_tracks_and_scores_match_declared_tolerances() {
    let mut fast_crop = [0; FAST_W * FAST_H];
    paint_fast_crop(&mut fast_crop);
    let (corners, corner_count) = independent_corners(&fast_crop, FAST_W, FAST_H, FAST_THRESHOLD);
    let mut reference_crop = [0; KLT_W * KLT_H];
    let mut target_crop = [0; KLT_W * KLT_H];
    paint_klt_crop(&mut reference_crop, 0.0, 0.0);
    paint_klt_crop(&mut target_crop, SHIFT.0, SHIFT.1);
    let expected = (FEATURE.0 + SHIFT.0, FEATURE.1 + SHIFT.1);
    assert!(corner_count > 0);
    for ((fast_base, fast_stride), (base, stride)) in FAST_LAYOUTS.into_iter().zip(KLT_LAYOUTS) {
        let mut fast_buffer = [0; 7 + FAST_H * 29];
        place_crop(
            &mut fast_buffer,
            &fast_crop,
            FAST_W,
            FAST_H,
            fast_base,
            fast_stride,
        );
        let image = view(&fast_buffer, FAST_W, FAST_H, fast_base, fast_stride);
        let mut retained = [EMPTY; 64];
        let count = detect_corners(image, FAST_THRESHOLD, &mut retained).unwrap();
        assert_eq!(count, corner_count);
        for index in 0..count {
            assert!(scores_match(retained[index].score, corners[index].score));
        }
        assert!(padding_untouched(
            &fast_buffer,
            FAST_W,
            FAST_H,
            fast_base,
            fast_stride
        ));
        let mut reference_buffer = [0; 5 + KLT_H * 31];
        let mut target_buffer = [0; 5 + KLT_H * 31];
        place_crop(
            &mut reference_buffer,
            &reference_crop,
            KLT_W,
            KLT_H,
            base,
            stride,
        );
        place_crop(&mut target_buffer, &target_crop, KLT_W, KLT_H, base, stride);
        let reference = view(&reference_buffer, KLT_W, KLT_H, base, stride);
        let target = view(&target_buffer, KLT_W, KLT_H, base, stride);
        let vector = track::track(&[reference], &[target], FEATURE, FEATURE).unwrap();
        let scalar = klt::track(&[reference], &[target], FEATURE, FEATURE).unwrap();
        assert!(tracks_recover(vector, expected));
        assert!(tracks_recover(scalar, expected));
        assert!(tracks_agree(vector, scalar));
        assert!(padding_untouched(
            &reference_buffer,
            KLT_W,
            KLT_H,
            base,
            stride
        ));
        assert!(padding_untouched(
            &target_buffer,
            KLT_W,
            KLT_H,
            base,
            stride
        ));
    }
}
