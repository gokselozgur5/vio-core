use vio_backend::stereo_depth_uncertainty;

const FOCAL_PX: f64 = 400.0;
const BASELINE_M: f64 = 0.1;

#[test]
fn variance_matches_symmetric_disparity_perturbations() {
    let depth = |disparity: f64| FOCAL_PX * BASELINE_M / disparity;
    for sigma in [0.5, 0.05] {
        for disparity in [40.0, 8.0, 4.0, 2.0] {
            let result = stereo_depth_uncertainty(FOCAL_PX, BASELINE_M, disparity, sigma).unwrap();
            let half = (depth(disparity - sigma) - depth(disparity + sigma)) / 2.0;
            let ratio: f64 = sigma / disparity;
            // The symmetric difference exceeds first order by 1 / (1 - ratio^2).
            let tolerance = 2.0 * ratio * ratio + 1e-12;
            assert!((result.variance_m2 / (half * half) - 1.0).abs() <= tolerance);
            assert!((result.depth_m - depth(disparity)).abs() < 1e-12);
        }
    }
    let example = stereo_depth_uncertainty(FOCAL_PX, BASELINE_M, 8.0, 0.5).unwrap();
    assert!((example.variance_m2 - 0.097_656_25).abs() < 1e-15);
}
