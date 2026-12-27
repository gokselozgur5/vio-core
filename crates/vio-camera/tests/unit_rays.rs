#![forbid(unsafe_code)]

use vio_camera::{
    CameraModel, DoubleSphere, KannalaBrandt, OmniCamera, Pinhole, PinholeRadTan, RadTan,
};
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

#[test]
fn distorted_and_wide_angle_models_return_unit_rays() {
    let [fx, fy, cx, cy] = INTRINSICS;
    let pinhole = Pinhole::new(fx, fy, cx, cy).unwrap();
    let radtan = RadTan::new([-0.12, 0.03, 0.001, -0.0005]).unwrap();
    let kb = KannalaBrandt::new(INTRINSICS, [0.02, -0.003, 0.0004, -0.00002], 2.4).unwrap();
    let double_sphere = DoubleSphere::new(INTRINSICS, -0.2, 0.6).unwrap();
    let omni = OmniCamera::new(INTRINSICS, 0.8).unwrap();
    let grid = pixels();

    assert_unit_rays(PinholeRadTan::new(pinhole, radtan), &grid, grid.len());
    assert_unit_rays(kb, &grid, grid.len());
    assert_unit_rays(double_sphere, &grid, grid.len());
    assert_unit_rays(omni, &grid, grid.len());
}
