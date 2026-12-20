use vio_camera::{CameraModel, KannalaBrandt};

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
}
