use vio_camera::{CameraModel, DoubleSphere, KannalaBrandt};

const STEPS: usize = 16;

fn ring_pixel(cx: f64, cy: f64, radius: f64, step: usize) -> [f64; 2] {
    let phi = (step as f64) * core::f64::consts::TAU / (STEPS as f64);
    [cx + radius * phi.cos(), cy + radius * phi.sin()]
}

fn components(ray: vio_math::Vec3<f64>) -> [f64; 3] {
    ray.into_rows().map(|[value]| value)
}

fn kb_camera() -> KannalaBrandt<f64> {
    KannalaBrandt::new([300.0, 200.0, 320.0, 240.0], [0.0; 4], 1.2).unwrap()
}

fn kb_bearing([u, v]: [f64; 2]) -> Option<[f64; 3]> {
    let mx = (u - 320.0) / 300.0;
    let my = (v - 240.0) / 200.0;
    let radius = mx.hypot(my);
    if radius > 1.2 {
        return None;
    }
    if radius == 0.0 {
        return Some([0.0, 0.0, 1.0]);
    }
    let (sin, cos) = radius.sin_cos();
    Some([mx / radius * sin, my / radius * sin, cos])
}

fn ds_camera() -> DoubleSphere<f64> {
    DoubleSphere::new([300.0, 240.0, 320.0, 200.0], -0.2, 0.6).unwrap()
}

fn ds_bearing([u, v]: [f64; 2]) -> Option<[f64; 3]> {
    let mx = (u - 320.0) / 300.0;
    let my = (v - 200.0) / 240.0;
    let r2 = mx * mx + my * my;
    let arg = 1.0 - 0.2 * r2;
    if arg < 0.0 {
        return None;
    }
    let mz = (1.0 - 0.36 * r2) / (0.6 * arg.sqrt() + 0.4);
    let second = mz * mz + 0.96 * r2;
    if second < 0.0 {
        return None;
    }
    let scale = (-0.2 * mz + second.sqrt()) / (mz * mz + r2);
    let ray = [scale * mx, scale * my, scale * mz + 0.2];
    let norm = ray[0].hypot(ray[1]).hypot(ray[2]);
    Some([ray[0] / norm, ray[1] / norm, ray[2] / norm])
}

#[test]
fn concentric_rings_cover_both_calibrated_fields() {
    let model = kb_camera();
    for radius in [0.0, 40.0, 120.0, 200.0, 240.0] {
        for step in 0..STEPS {
            let pixel = ring_pixel(320.0, 240.0, radius, step);
            let expected = kb_bearing(pixel).expect("calibrated Kannala-Brandt ring");
            let actual = components(CameraModel::unproject(&model, &pixel).unwrap());
            for (got, want) in actual.into_iter().zip(expected) {
                assert!(
                    (got - want).abs() <= 1e-12,
                    "kb radius {radius} step {step}: {got} vs {want}"
                );
            }
        }
    }
    let model = ds_camera();
    for radius in [0.0, 80.0, 200.0, 400.0, 530.0] {
        for step in 0..STEPS {
            let pixel = ring_pixel(320.0, 200.0, radius, step);
            let expected = ds_bearing(pixel).expect("calibrated double-sphere ring");
            let actual = components(CameraModel::unproject(&model, &pixel).unwrap());
            for (got, want) in actual.into_iter().zip(expected) {
                assert!(
                    (got - want).abs() <= 1e-12,
                    "ds radius {radius} step {step}: {got} vs {want}"
                );
            }
        }
    }
}

fn assert_unit_ray(ray: [f64; 3]) {
    assert!(ray.into_iter().all(f64::is_finite));
    assert!((ray[0].hypot(ray[1]).hypot(ray[2]) - 1.0).abs() <= 1e-12);
}

#[test]
fn valid_arcs_keep_unit_rays_and_stable_transitions() {
    let kb = kb_camera();
    let ds = ds_camera();
    for step in 0..STEPS {
        let kb_pixel = ring_pixel(320.0, 240.0, 300.0, step);
        match (kb_bearing(kb_pixel), CameraModel::unproject(&kb, &kb_pixel)) {
            (Some(_), Ok(ray)) => assert_unit_ray(components(ray)),
            (None, Err(_)) => {}
            other => panic!("kb step {step}: {other:?}"),
        }
        let ds_pixel = ring_pixel(320.0, 200.0, 600.0, step);
        match (ds_bearing(ds_pixel), CameraModel::unproject(&ds, &ds_pixel)) {
            (Some(_), Ok(ray)) => assert_unit_ray(components(ray)),
            (None, Err(_)) => {}
            other => panic!("ds step {step}: {other:?}"),
        }
    }
    assert!(CameraModel::unproject(&kb, &ring_pixel(320.0, 240.0, 300.0, 0)).is_ok());
    assert!(CameraModel::unproject(&kb, &ring_pixel(320.0, 240.0, 300.0, 4)).is_err());
    assert!(CameraModel::unproject(&ds, &ring_pixel(320.0, 200.0, 600.0, 0)).is_ok());
    assert!(CameraModel::unproject(&ds, &ring_pixel(320.0, 200.0, 600.0, 4)).is_err());
    assert_eq!(first_excluded(&kb, 320.0, 240.0, 4, 280, kb_bearing), 241);
    assert_eq!(first_excluded(&ds, 320.0, 200.0, 4, 560, ds_bearing), 537);
}

fn first_excluded<M: CameraModel<f64>>(
    model: &M,
    cx: f64,
    cy: f64,
    step: usize,
    limit: usize,
    expected: fn([f64; 2]) -> Option<[f64; 3]>,
) -> usize {
    let mut first = None;
    for radius in 0..=limit {
        let pixel = ring_pixel(cx, cy, radius as f64, step);
        let ok = CameraModel::unproject(model, &pixel).is_ok();
        assert_eq!(ok, expected(pixel).is_some(), "radius {radius} step {step}");
        if ok {
            assert!(first.is_none(), "re-entered at radius {radius} step {step}");
        } else {
            first.get_or_insert(radius);
        }
    }
    first.expect("excluded radius")
}
