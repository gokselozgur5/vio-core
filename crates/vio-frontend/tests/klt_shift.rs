//! Tracking a textured scene whose shift between two frames is known exactly.

use vio_frontend::klt::track_forward_backward;
use vio_frontend::pyramid::{build_pyramid, pyramid_len, GrayImage};

const SIZE: (usize, usize) = (752, 480);
type Point = (f64, f64);

fn hash(x: i64, y: i64, seed: u64) -> f64 {
    let mut h = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
        ^ seed.wrapping_mul(0x1656_67b1_9e37_79f9);
    h = (h ^ (h >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    ((h ^ (h >> 32)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Smoothly interpolated lattice noise in `0..1` with the given cell size.
fn value_noise(x: f64, y: f64, cell: f64, seed: u64) -> f64 {
    let (gx, gy) = (x / cell, y / cell);
    let (ix, iy) = (gx.floor(), gy.floor());
    let (u, v) = (gx - ix, gy - iy);
    let (u, v) = (u * u * (3.0 - 2.0 * u), v * v * (3.0 - 2.0 * v));
    let at = |dx, dy| hash(ix as i64 + dx, iy as i64 + dy, seed);
    let top = (1.0 - u) * at(0, 0) + u * at(1, 0);
    let bottom = (1.0 - u) * at(0, 1) + u * at(1, 1);
    (1.0 - v) * top + v * bottom
}

/// Five octaves of texture moved by `shift`, with pixel noise of two gray levels.
fn scene(shift: Point, frame: u64) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(SIZE.0 * SIZE.1);
    for y in 0..SIZE.1 {
        for x in 0..SIZE.0 {
            let (sx, sy) = (x as f64 - shift.0, y as f64 - shift.1);
            let cells = [3.0, 6.0, 12.0, 24.0, 48.0];
            let texture = cells.iter().enumerate();
            let texture = texture.map(|(k, &cell)| 51.0 * value_noise(sx, sy, cell, k as u64));
            let noise = 2.0 * (2.0 * hash(x as i64, y as i64, 100 + frame) - 1.0);
            pixels.push((texture.sum::<f64>() + noise).round().clamp(0.0, 255.0) as u8);
        }
    }
    pixels
}

/// Blurs with the 3 by 3 kernel `[1 2 1]` squared, repeating the border pixel.
fn blur(pixels: &[u8]) -> Vec<u8> {
    let at = |x: usize, y: usize| u32::from(pixels[y * SIZE.0 + x]);
    let near = |i: usize, n: usize| [i.saturating_sub(1), i, (i + 1).min(n - 1)];
    let mut out = Vec::with_capacity(pixels.len());
    for y in 0..SIZE.1 {
        for x in 0..SIZE.0 {
            let (xs, ys) = (near(x, SIZE.0), near(y, SIZE.1));
            let row = |y| at(xs[0], y) + 2 * at(xs[1], y) + at(xs[2], y);
            out.push(((row(ys[0]) + 2 * row(ys[1]) + row(ys[2]) + 8) / 16) as u8);
        }
    }
    out
}

fn levels(pixels: &[u8], storage: &mut Vec<u8>) -> Vec<(usize, (usize, usize))> {
    storage.resize(pyramid_len(SIZE, 3).unwrap(), 0);
    let image = GrayImage::new(pixels, SIZE, SIZE.0).unwrap();
    let mut offset = 0;
    let sizes = build_pyramid(image, 3, storage)
        .unwrap()
        .map(|level| level.size());
    sizes
        .map(|size| {
            offset += size.0 * size.1;
            (offset - size.0 * size.1, size)
        })
        .collect()
}

fn view<'a>(storage: &'a [u8], layout: &[(usize, (usize, usize))]) -> Vec<GrayImage<'a>> {
    let level = |&(at, size): &(usize, (usize, usize))| {
        GrayImage::new(&storage[at..at + size.0 * size.1], size, size.0).unwrap()
    };
    layout.iter().map(level).collect()
}

/// Counts tracks within one pixel of the truth, and accepted tracks farther off.
fn tracked(points: &[Point], shift: Point, blurred: bool) -> (usize, usize) {
    let (first, mut second) = (scene((0.0, 0.0), 0), scene(shift, 1));
    if blurred {
        second = blur(&second);
    }
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let (la, lb) = (levels(&first, &mut a), levels(&second, &mut b));
    let (va, vb) = (view(&a, &la), view(&b, &lb));
    let (mut good, mut wrong) = (0, 0);
    for &point in points {
        let truth = (point.0 + shift.0, point.1 + shift.1);
        if let Ok((end, _)) = track_forward_backward(&va, &vb, point, point, 1.0) {
            if (end.0 - truth.0).hypot(end.1 - truth.1) <= 1.0 {
                good += 1;
            } else {
                wrong += 1;
            }
        }
    }
    (good, wrong)
}

/// A 24 pixel grid that stays 48 pixels away from the border: 448 points.
fn interior() -> Vec<Point> {
    let rows = (48..SIZE.1 - 48).step_by(24);
    let columns = || (48..SIZE.0 - 48).step_by(24);
    rows.flat_map(|y| columns().map(move |x| (x as f64, y as f64)))
        .collect()
}

/// Points 6 and 10 pixels from the border whose shifted position stays 5 pixels inside.
fn band(shift: Point) -> Vec<Point> {
    let mut points = Vec::new();
    for d in [6, 10] {
        for x in (30..SIZE.0 - 30).step_by(24) {
            points.extend([(x, d), (x, SIZE.1 - 1 - d)]);
        }
        for y in (30..SIZE.1 - 30).step_by(24) {
            points.extend([(d, y), (SIZE.0 - 1 - d, y)]);
        }
    }
    let inside = |v: f64, n: usize| v >= 5.0 && v <= (n - 6) as f64;
    let points = points.into_iter().map(|(x, y)| (x as f64, y as f64));
    points
        .filter(|p| inside(p.0 + shift.0, SIZE.0) && inside(p.1 + shift.1, SIZE.1))
        .collect()
}

#[test]
fn follows_shifts_wider_than_the_window() {
    // (shift, least within one pixel, most accepted elsewhere), of 448 points.
    let cases = [((11.0, 2.5), 430, 2), ((15.5, 4.0), 295, 8)];
    for (shift, least, most) in cases {
        let (near, far) = tracked(&interior(), shift, false);
        assert!(
            near >= least && far <= most,
            "{shift:?}: {near} near, {far} far"
        );
    }
}

#[test]
fn follows_a_small_shift_into_a_blurred_frame() {
    for shift in [(0.25, 0.1), (2.5, 1.0)] {
        let (near, far) = tracked(&interior(), shift, true);
        assert!(near >= 445 && far == 0, "{shift:?}: {near} near, {far} far");
    }
}

#[test]
fn follows_points_whose_window_crosses_the_border() {
    // (shift, least within one pixel), of 123 points; at most two elsewhere.
    for (shift, least) in [((7.25, -3.0), 115), ((11.0, 2.5), 105)] {
        let (near, far) = tracked(&band(shift), shift, false);
        assert!(
            near >= least && far <= 2,
            "{shift:?}: {near} near, {far} far"
        );
    }
}
