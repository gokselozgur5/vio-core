use vio_backend::{reanchor, InverseDepthLandmark, Reanchor};
use vio_camera::Pinhole;
use vio_math::{Se3, So3, Vec3, VioError};

const WORLD: [f64; 3] = [0.5, 0.2, 4.0];

fn vector([x, y, z]: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows([[x], [y], [z]])
}

fn pose(yaw: f64, trans: [f64; 3]) -> Se3<f64> {
    Se3 {
        rot: So3::exp(&vector([0.0, yaw, 0.0])).unwrap(),
        trans: vector(trans),
    }
}

fn old_landmark() -> InverseDepthLandmark {
    InverseDepthLandmark::new([0.125, 0.05], 0.25).unwrap()
}

#[test]
fn moved_anchor_preserves_world_point_and_projection() {
    let new_host = pose(0.3, [1.0, 0.0, 0.0]);
    let outcome = reanchor(&old_landmark(), &Se3::identity(), &[new_host]).unwrap();
    let Reanchor::Moved { host: 0, landmark } = outcome else {
        panic!("expected a move to the only host, got {outcome:?}");
    };
    let ([x, y], rho) = landmark.bearing_and_inverse_depth();
    let z = -0.5 * 0.3_f64.sin() + 4.0 * 0.3_f64.cos();
    assert!((rho - 1.0 / z).abs() < 1e-12);
    assert!((rho - 0.272214).abs() < 1e-6);
    let rebuilt = new_host.act(&vector([x / rho, y / rho, 1.0 / rho]));
    for ([actual], expected) in rebuilt.unwrap().into_rows().into_iter().zip(WORLD) {
        assert!((actual - expected).abs() < 1e-12);
    }
    let camera = Pinhole::new(1.0, 1.0, 0.0, 0.0).unwrap();
    let third = pose(-0.2, [-0.4, 0.3, 0.5]);
    let in_third = third.inverse().unwrap().act(&vector(WORLD)).unwrap();
    let observed = camera.project(&in_third).unwrap();
    let residual = landmark.residual(&camera, &new_host, &third, observed);
    assert!(residual.unwrap().into_iter().all(|v| v.abs() < 1e-12));
}

#[test]
fn hosts_behind_the_point_are_skipped_then_retired() {
    let behind = pose(core::f64::consts::PI, [0.0; 3]);
    let ahead = pose(0.3, [1.0, 0.0, 0.0]);
    let run = |hosts: &[Se3<f64>]| reanchor(&old_landmark(), &Se3::identity(), hosts);
    assert_eq!(run(&[behind, behind]), Ok(Reanchor::Retire));
    assert_eq!(run(&[]), Ok(Reanchor::Retire));
    assert!(matches!(
        run(&[behind, ahead]),
        Ok(Reanchor::Moved { host: 1, .. })
    ));
}

#[test]
fn nonfinite_poses_are_rejected() {
    let good = pose(0.3, [1.0, 0.0, 0.0]);
    let bad = pose(0.0, [f64::NAN, 0.0, 0.0]);
    let error = Err(VioError::NonFiniteInput);
    assert_eq!(reanchor(&old_landmark(), &bad, &[good]), error);
    assert_eq!(reanchor(&old_landmark(), &bad, &[]), error);
    assert_eq!(reanchor(&old_landmark(), &good, &[good, bad]), error);
}

#[test]
fn best_view_wins_over_first_positive_depth() {
    let grazing = pose(0.0, [0.0, 0.0, 4.0 - 4e-16]);
    let facing = pose(0.0, [0.0, 0.0, 1.0]);
    for (hosts, chosen) in [([grazing, facing], 1), ([facing, grazing], 0)] {
        let outcome = reanchor(&old_landmark(), &Se3::identity(), &hosts).unwrap();
        let Reanchor::Moved { host, landmark } = outcome else {
            panic!("expected a move, got {outcome:?}");
        };
        assert_eq!(host, chosen);
        let ([x, y], rho) = landmark.bearing_and_inverse_depth();
        assert!((x - 1.0 / 6.0).abs() < 1e-12);
        assert!((y - 1.0 / 15.0).abs() < 1e-12);
        assert!((rho - 1.0 / 3.0).abs() < 1e-12);
    }
}

#[test]
fn equal_views_keep_the_lower_index() {
    let host = pose(0.3, [1.0, 0.0, 0.0]);
    let outcome = reanchor(&old_landmark(), &Se3::identity(), &[host, host]);
    assert!(matches!(outcome, Ok(Reanchor::Moved { host: 0, .. })));
}

#[test]
fn overflowing_host_does_not_hide_a_usable_one() {
    let landmark = InverseDepthLandmark::new([0.0, 0.0], 1e300).unwrap();
    let good = pose(0.0, [0.0, 0.0, 0.0]);
    let near = pose(0.0, [0.0, 0.0, 1e-300 * (1.0 - 1e-15)]);
    let run = |hosts: &[Se3<f64>]| reanchor(&landmark, &Se3::identity(), hosts);
    for (hosts, chosen) in [([good, near], 0), ([near, good], 1)] {
        let outcome = run(&hosts).unwrap();
        let Reanchor::Moved { host, landmark } = outcome else {
            panic!("expected a move, got {outcome:?}");
        };
        assert_eq!(host, chosen);
        let (_, rho) = landmark.bearing_and_inverse_depth();
        assert!((rho / 1e300 - 1.0).abs() < 1e-12);
    }
    assert_eq!(run(&[near]), Err(VioError::NonFiniteInput));
}

#[test]
fn off_axis_angle_ranks_hosts_not_depth() {
    let hosts = [pose(0.0, [0.0, 0.0, 0.0]), pose(0.0, [0.5, 0.2, 1.0])];
    let outcome = reanchor(&old_landmark(), &Se3::identity(), &hosts).unwrap();
    let Reanchor::Moved { host: 1, landmark } = outcome else {
        panic!("expected a move to the facing host, got {outcome:?}");
    };
    let ([x, y], rho) = landmark.bearing_and_inverse_depth();
    assert!(x.abs() < 1e-12 && y.abs() < 1e-12);
    assert!((rho - 1.0 / 3.0).abs() < 1e-12);
}

#[test]
fn unrepresentable_hosts_do_not_hide_a_usable_one() {
    let origin = Se3::identity();
    let top = pose(0.0, [0.0, 0.0, 1e308]);
    let bottom = pose(0.0, [0.0, 0.0, -1e308]);
    let ahead = InverseDepthLandmark::new([0.0, 0.0], 0.25).unwrap();
    let grazing = InverseDepthLandmark::new([1e30, 0.0], 1e-300).unwrap();
    let turned = pose(0.5, [0.0; 3]);
    for (landmark, old, bad) in [(ahead, top, bottom), (grazing, origin, turned)] {
        for (hosts, host) in [([old, bad], 0), ([bad, old], 1)] {
            let expected = Ok(Reanchor::Moved { host, landmark });
            assert_eq!(reanchor(&landmark, &old, &hosts), expected);
        }
        let alone = reanchor(&landmark, &old, &[bad]);
        assert_eq!(alone, Err(VioError::NonFiniteInput));
    }
}

#[test]
fn finite_host_with_overflowing_inverse_does_not_hide_a_usable_one() {
    let origin = Se3::identity();
    let distant = pose(core::f64::consts::FRAC_PI_4, [1.7e308, 0.0, 1.7e308]);
    assert_eq!(distant.inverse(), Err(VioError::NonFiniteInput));
    let landmark = old_landmark();
    for (hosts, host) in [([origin, distant], 0), ([distant, origin], 1)] {
        let expected = Ok(Reanchor::Moved { host, landmark });
        assert_eq!(reanchor(&landmark, &origin, &hosts), expected);
    }
    let alone = reanchor(&landmark, &origin, &[distant]);
    assert_eq!(alone, Err(VioError::NonFiniteInput));
}
