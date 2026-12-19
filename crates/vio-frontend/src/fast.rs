use crate::pyramid::GrayImage;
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
const ARC_LEN: usize = 9;
/// Scores a center on a radius-three FAST ring.
///
/// The score is the largest minimum contrast across all circular runs of nine
/// pixels of the same polarity relative to the center. Unscorable centers
/// and centers without a qualifying run have score zero.
pub fn corner_score(image: GrayImage<'_>, x: usize, y: usize) -> u8 {
    let (width, height) = image.size();
    if !(3..width.saturating_sub(3)).contains(&x) || !(3..height.saturating_sub(3)).contains(&y) {
        return 0;
    }
    let center = image.row(y).unwrap()[x];
    let mut ring = [0; RING.len() + ARC_LEN - 1];
    for (sample, (dx, dy)) in ring.iter_mut().zip(RING.into_iter().cycle()) {
        *sample = image.row(y.wrapping_add_signed(dy)).unwrap()[x.wrapping_add_signed(dx)];
    }
    let mut score = 0;
    for arc in ring.windows(ARC_LEN) {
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
