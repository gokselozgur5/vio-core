use vio_frontend::patch::PatchSample;
use vio_frontend::track::PatchNormal;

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
