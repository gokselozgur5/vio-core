use vio_frontend::flow_seed::{seed_from_rotation, FlowSeed};
use vio_math::{So3, Vec3};

const INTRINSICS: (f64, f64, f64, f64) = (100.0, 100.0, 64.0, 48.0);
const PREVIOUS: (f64, f64) = (64.0, 48.0);

fn about_y(angle: f64) -> So3<f64> {
    So3::exp(&Vec3::from_rows([[0.0], [angle], [0.0]])).unwrap()
}

fn assert_seed(seed: FlowSeed, pixel: (f64, f64), used_prior: bool) {
    assert!((seed.pixel.0 - pixel.0).abs() < 1e-9, "{seed:?}");
    assert!((seed.pixel.1 - pixel.1).abs() < 1e-9, "{seed:?}");
    assert_eq!(seed.used_prior, used_prior);
}

#[test]
fn warps_the_bearing_and_scales_to_the_coarsest_level() {
    let rotation = about_y(0.1f64.atan());
    let seed = seed_from_rotation(PREVIOUS, INTRINSICS, rotation, 2);
    assert_seed(seed, (18.5, 12.0), true);
}

#[test]
fn falls_back_to_the_previous_pixel_without_a_usable_projection() {
    for degrees in [90.0_f64, 135.0] {
        let rotation = about_y(degrees.to_radians());
        let seed = seed_from_rotation(PREVIOUS, INTRINSICS, rotation, 2);
        assert_seed(seed, (16.0, 12.0), false);
    }
    // A zero focal length makes the rotated bearing non-finite.
    let intrinsics = (0.0, 100.0, 60.0, 48.0);
    let seed = seed_from_rotation(PREVIOUS, intrinsics, So3::identity(), 2);
    assert_seed(seed, (16.0, 12.0), false);
}

#[test]
fn warps_an_off_centre_pixel_with_unequal_focal_lengths() {
    let quarter_turn = So3::exp(&Vec3::from_rows([[0.0], [0.0], [90.0_f64.to_radians()]])).unwrap();
    let seed = seed_from_rotation((84.0, 58.0), (100.0, 50.0, 64.0, 48.0), quarter_turn, 2);
    assert_seed(seed, (11.0, 14.5), true);
}
