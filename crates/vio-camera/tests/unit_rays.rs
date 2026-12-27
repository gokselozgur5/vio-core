#![forbid(unsafe_code)]

use vio_camera::{CameraModel, Pinhole};
use vio_math::{Vec3, VioError};

const INTRINSICS: [f64; 4] = [350.0, 280.0, 300.0, 210.0];

/// A grid over a 640 by 480 image with its corners, then the principal point.
fn pixels() -> Vec<[f64; 2]> {
    let mut pixels: Vec<_> = (0..=8)
        .flat_map(|i| {
            (0..=6).map(move |j| [639.0 * f64::from(i) / 8.0, 479.0 * f64::from(j) / 6.0])
        })
        .collect();
    pixels.push([INTRINSICS[2], INTRINSICS[3]]);
    pixels
}

fn assert_unit(ray: Vec3<f64>, pixel: [f64; 2]) {
    let [[x], [y], [z]] = ray.into_rows();
    let length = x.hypot(y).hypot(z);
    assert!((length - 1.0).abs() <= 1e-12, "{pixel:?}: {length}");
}

/// Checks both trait entry points and requires `minimum` accepted pixels.
fn assert_unit_rays(camera: impl CameraModel<f64>, pixels: &[[f64; 2]], minimum: usize) {
    let mut batch = vec![Err(VioError::InvalidParameter); pixels.len()];
    camera.unproject_batch(pixels, &mut batch).unwrap();
    let mut accepted = 0;
    for (&pixel, batched) in pixels.iter().zip(batch) {
        let single = camera.unproject(&pixel);
        assert_eq!(single.is_ok(), batched.is_ok(), "{pixel:?}");
        if let (Ok(single), Ok(batched)) = (single, batched) {
            assert_unit(single, pixel);
            assert_unit(batched, pixel);
            accepted += 1;
        }
    }
    assert!(accepted >= minimum, "accepted only {accepted} pixels");
}

#[test]
fn pinhole_rays_have_unit_length() {
    let [fx, fy, cx, cy] = INTRINSICS;
    let mut grid = pixels();
    grid.push([1e200, 1e200]);
    assert_unit_rays(Pinhole::new(fx, fy, cx, cy).unwrap(), &grid, grid.len());
    let camera = Pinhole::new(100.0, 100.0, 0.0, 0.0).unwrap();
    assert_unit_rays(camera, &[[100.0, 60.0]], 1);
}
