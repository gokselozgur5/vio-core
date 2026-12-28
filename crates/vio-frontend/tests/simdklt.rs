use vio_frontend::klt::{self, KltError};
use vio_frontend::patch::{sample_bilinear, sample_patch, PatchSample};
use vio_frontend::pyramid::{build_pyramid, pyramid_len, GrayImage};
use vio_frontend::track::{accumulate, track, PatchNormal, TrackError};

const SIDE: usize = 67;
const WINDOW: usize = 9;
const AREA: usize = WINDOW * WINDOW;
const RADIUS: f64 = 4.0;

fn texture(x: f64, y: f64) -> f64 {
    115.0 + 28.0 * (0.24 * x).sin() + 31.0 * (0.19 * y).cos() + 19.0 * (0.14 * (x + y)).sin()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
}

fn blank_sample() -> PatchSample {
    PatchSample {
        intensity: 0.0,
        dx: 0.0,
        dy: 0.0,
    }
}

fn assert_normals_match(vector: PatchNormal, scalar: PatchNormal) {
    assert!(close(vector.xx, scalar.xx) && close(vector.xy, scalar.xy));
    assert!(close(vector.yy, scalar.yy) && close(vector.squared_error, scalar.squared_error));
    assert!(close(vector.bx, scalar.bx) && close(vector.by, scalar.by));
}

fn scalar_klt_arrays(
    reference: GrayImage<'_>,
    target: GrayImage<'_>,
    (x, y): (f64, f64),
    (u, v): (f64, f64),
) -> ([f64; AREA], [f64; AREA], [f64; AREA], PatchNormal) {
    let mut template = [blank_sample(); AREA];
    sample_patch(
        reference,
        (x - RADIUS, y - RADIUS),
        (WINDOW, WINDOW),
        &mut template,
    )
    .unwrap();
    let mut residuals = [0.0; AREA];
    let mut dx = [0.0; AREA];
    let mut dy = [0.0; AREA];
    let mut acc = PatchNormal {
        xx: 0.0,
        xy: 0.0,
        yy: 0.0,
        bx: 0.0,
        by: 0.0,
        squared_error: 0.0,
    };
    for index in 0..AREA {
        let i = (index % WINDOW) as f64 - RADIUS;
        let j = (index / WINDOW) as f64 - RADIUS;
        let current = sample_bilinear(target, (u + i, v + j)).unwrap();
        let residual = template[index].intensity - current.intensity;
        residuals[index] = residual;
        dx[index] = current.dx;
        dy[index] = current.dy;
        acc.squared_error += residual * residual;
        acc.xx += current.dx * current.dx;
        acc.xy += current.dx * current.dy;
        acc.yy += current.dy * current.dy;
        acc.bx += current.dx * residual;
        acc.by += current.dy * residual;
    }
    (residuals, dx, dy, acc)
}

fn assert_vector_matches_klt_arrays(
    reference: &[PatchSample],
    current: &[PatchSample],
    residuals: &[f64],
    dx: &[f64],
    dy: &[f64],
    scalar: PatchNormal,
) {
    assert_eq!(reference.len(), AREA);
    assert!(residuals.iter().any(|value| *value != 0.0));
    assert!(dx.iter().chain(dy.iter()).any(|value| *value != 0.0));
    for index in 0..AREA {
        assert!(close(
            reference[index].intensity - current[index].intensity,
            residuals[index]
        ));
        assert!(close(current[index].dx, dx[index]) && close(current[index].dy, dy[index]));
    }
    assert_normals_match(accumulate(reference, current).unwrap(), scalar);
}

#[test]
fn vector_residuals_and_gradients_match_scalar_reference_patches() {
    let pixels: [u8; SIDE * SIDE] =
        core::array::from_fn(|i| texture((i % SIDE) as f64, (i / SIDE) as f64).round() as u8);
    let image = GrayImage::new(&pixels, (SIDE, SIDE), SIDE).unwrap();
    let feature = (32.25, 33.5);
    let estimate = (33.6, 32.85);
    let (residuals, dx, dy, scalar) = scalar_klt_arrays(image, image, feature, estimate);
    let mut reference = [blank_sample(); AREA];
    let mut current = [blank_sample(); AREA];
    sample_patch(
        image,
        (feature.0 - RADIUS, feature.1 - RADIUS),
        (WINDOW, WINDOW),
        &mut reference,
    )
    .unwrap();
    sample_patch(
        image,
        (estimate.0 - RADIUS, estimate.1 - RADIUS),
        (WINDOW, WINDOW),
        &mut current,
    )
    .unwrap();
    assert_vector_matches_klt_arrays(&reference, &current, &residuals, &dx, &dy, scalar);
}

fn map_klt(result: Result<(f64, f64), KltError>) -> Result<(f64, f64), TrackError> {
    result.map_err(|error| match error {
        KltError::InvalidPyramid => TrackError::InvalidPyramid,
        KltError::Sampling(error) => TrackError::Sampling(error),
        KltError::IllConditioned => TrackError::IllConditioned,
        KltError::Diverged => TrackError::Diverged,
    })
}

#[test]
fn vector_track_decisions_match_scalar_klt() {
    let pixels: [u8; SIDE * SIDE] =
        core::array::from_fn(|i| texture((i % SIDE) as f64, (i / SIDE) as f64).round() as u8);
    let shifted: [u8; SIDE * SIDE] = core::array::from_fn(|i| {
        texture((i % SIDE) as f64 - 1.35, (i / SIDE) as f64 + 0.65).round() as u8
    });
    let image = GrayImage::new(&pixels, (SIDE, SIDE), SIDE).unwrap();
    let target = GrayImage::new(&shifted, (SIDE, SIDE), SIDE).unwrap();
    let feature = (33.2, 31.4);
    let vector = track(&[image], &[target], feature, feature);
    let scalar = map_klt(klt::track(&[image], &[target], feature, feature));
    match (vector, scalar) {
        (Ok(vector), Ok(scalar)) => {
            assert!((vector.0 - scalar.0).abs() < 1e-6);
            assert!((vector.1 - scalar.1).abs() < 1e-6);
        }
        (vector, scalar) => assert_eq!(vector, scalar),
    }
}

fn scalar_from_samples(reference: &[PatchSample], current: &[PatchSample]) -> PatchNormal {
    let mut acc = PatchNormal {
        xx: 0.0,
        xy: 0.0,
        yy: 0.0,
        bx: 0.0,
        by: 0.0,
        squared_error: 0.0,
    };
    for (sample, observed) in reference.iter().zip(current) {
        let residual = sample.intensity - observed.intensity;
        acc.squared_error += residual * residual;
        acc.xx += observed.dx * observed.dx;
        acc.xy += observed.dx * observed.dy;
        acc.yy += observed.dy * observed.dy;
        acc.bx += observed.dx * residual;
        acc.by += observed.dy * residual;
    }
    acc
}

#[test]
fn unaligned_rows_and_vector_tails_match_scalar_reference_patches() {
    let stride = SIDE + 3;
    let mut packed = [0u8; (SIDE + 3) * SIDE];
    for y in 0..SIDE {
        for x in 0..SIDE {
            packed[y * stride + x] = texture(x as f64, y as f64).round() as u8;
        }
    }
    let image = GrayImage::new(&packed, (SIDE, SIDE), stride).unwrap();
    let feature = (32.25, 33.5);
    let estimate = (33.6, 32.85);
    let (residuals, dx, dy, scalar) = scalar_klt_arrays(image, image, feature, estimate);
    let mut reference = [blank_sample(); AREA];
    let mut current = [blank_sample(); AREA];
    sample_patch(
        image,
        (feature.0 - RADIUS, feature.1 - RADIUS),
        (WINDOW, WINDOW),
        &mut reference,
    )
    .unwrap();
    sample_patch(
        image,
        (estimate.0 - RADIUS, estimate.1 - RADIUS),
        (WINDOW, WINDOW),
        &mut current,
    )
    .unwrap();
    assert_eq!(AREA % 4, 1);
    assert_vector_matches_klt_arrays(&reference, &current, &residuals, &dx, &dy, scalar);
    let tail = scalar_from_samples(&reference[..5], &current[..5]);
    assert!(reference[..5]
        .iter()
        .zip(&current[..5])
        .any(|(a, b)| a.intensity != b.intensity));
    assert!(current[..5]
        .iter()
        .any(|sample| sample.dx != 0.0 || sample.dy != 0.0));
    assert_normals_match(accumulate(&reference[..5], &current[..5]).unwrap(), tail);
}

#[test]
fn weak_texture_rejection_matches_scalar_klt() {
    let flat = [60u8; SIDE * SIDE];
    let weak = GrayImage::new(&flat, (SIDE, SIDE), SIDE).unwrap();
    let textured_pixels: [u8; SIDE * SIDE] =
        core::array::from_fn(|i| texture((i % SIDE) as f64, (i / SIDE) as f64).round() as u8);
    let textured = GrayImage::new(&textured_pixels, (SIDE, SIDE), SIDE).unwrap();
    let center = (33.5, 33.5);
    assert_eq!(
        track(&[weak], &[textured], center, center),
        Err(TrackError::IllConditioned)
    );
    assert_eq!(
        map_klt(klt::track(&[weak], &[textured], center, center)),
        Err(TrackError::IllConditioned)
    );
}

#[test]
fn vector_track_converges_when_steps_alternate() {
    let scene = |cx: f64| -> [u8; SIDE * SIDE] {
        core::array::from_fn(|i| {
            let (x, y) = ((i % SIDE) as f64, (i / SIDE) as f64);
            (35.0 + (x - cx).powi(2) + (y - 32.0).powi(2))
                .min(230.0)
                .round() as u8
        })
    };
    for (from, to) in [(32.0, 32.25), (24.0, 22.25)] {
        let (pixels, shifted) = (scene(from), scene(to));
        let reference = GrayImage::new(&pixels, (SIDE, SIDE), SIDE).unwrap();
        let target = GrayImage::new(&shifted, (SIDE, SIDE), SIDE).unwrap();
        let center = (from, 32.0);
        let vector = track(&[reference], &[target], center, center).unwrap();
        let scalar = klt::track(&[reference], &[target], center, center).unwrap();
        assert!((vector.0 - scalar.0).abs() < 1e-6, "x={}", vector.0);
        assert!((vector.1 - scalar.1).abs() < 1e-6, "y={}", vector.1);
        assert!((vector.0 - to).abs() < 0.02, "x={}", vector.0);
        assert!((vector.1 - 32.0).abs() < 0.02, "y={}", vector.1);
    }

    // The coarse levels of this spot need the wider alternation bound.
    let spot = |cx: f64| -> [u8; SIDE * SIDE] {
        core::array::from_fn(|i| {
            let (x, y) = ((i % SIDE) as f64, (i / SIDE) as f64);
            let radius = (x - cx).powi(2) + (y - 32.0).powi(2);
            (30.0 + 180.0 * (-radius / 6.0).exp()).round() as u8
        })
    };
    let (pixels, shifted) = (spot(24.0), spot(25.5));
    let len = pyramid_len((SIDE, SIDE), 3).unwrap();
    let (mut first, mut second) = (vec![0; len], vec![0; len]);
    let image = GrayImage::new(&pixels, (SIDE, SIDE), SIDE).unwrap();
    let reference: Vec<_> = build_pyramid(image, 3, &mut first).unwrap().collect();
    let image = GrayImage::new(&shifted, (SIDE, SIDE), SIDE).unwrap();
    let target: Vec<_> = build_pyramid(image, 3, &mut second).unwrap().collect();
    let center = (24.0, 32.0);
    let (x, y) = track(&reference, &target, center, center).unwrap();
    assert!((x - 25.5).abs() < 0.02, "x={x}");
    assert!((y - 32.0).abs() < 0.02, "y={y}");
}

#[test]
fn vector_track_keeps_the_limits_on_alternating_steps() {
    let scene = |k: f64, cx: f64, offset: f64| -> [u8; SIDE * SIDE] {
        core::array::from_fn(|i| {
            let (x, y) = ((i % SIDE) as f64, (i / SIDE) as f64);
            let bowl = 35.0 + k * ((x - cx).powi(2) + (y - 32.0).powi(2));
            (bowl.min(230.0) + offset).round() as u8
        })
    };
    // Twice the contrast makes every step -2 times the error, so the first row
    // alternates by 0.5 px, above the step bound. The second exceeds the RMS limit.
    let rows = [
        (
            scene(1.0, 32.0, 0.0),
            scene(1.0, 32.0, 0.0).map(|pixel| pixel.saturating_mul(2) - 48),
            32.25,
        ),
        (scene(16.0, 32.0, 0.0), scene(16.0, 32.25, 25.0), 32.0),
    ];
    for (row, (pixels, shifted, start)) in rows.into_iter().enumerate() {
        let reference = GrayImage::new(&pixels, (SIDE, SIDE), SIDE).unwrap();
        let target = GrayImage::new(&shifted, (SIDE, SIDE), SIDE).unwrap();
        assert_eq!(
            track(&[reference], &[target], (32.0, 32.0), (start, 32.0)),
            Err(TrackError::Diverged),
            "row {row}"
        );
    }
}
