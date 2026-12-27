use vio_camera::{Pinhole, RectifiedStereo, StereoRectification};
use vio_math::{Matrix, Se3, So3, Vec3, VioError};

fn pose(rotation: [f64; 3], trans: [f64; 3]) -> Se3<f64> {
    let [x, y, z] = rotation;
    Se3 {
        rot: So3::exp(&Vec3::from_rows([[x], [y], [z]])).unwrap(),
        trans: Vec3::from_rows(trans.map(|v| [v])),
    }
}

#[test]
fn degenerate_geometry_is_a_typed_error() {
    let turn = [0.0, 5.0_f64.to_radians(), 0.0];
    for trans in [[0.0; 3], [0.0, 0.0, 0.1]] {
        let result = StereoRectification::new(&pose([0.0; 3], trans));
        assert_eq!(result, Err(VioError::InvalidParameter), "{trans:?}");
    }
    assert_eq!(
        StereoRectification::new(&pose(turn, [0.0; 3])),
        Err(VioError::InvalidParameter)
    );
    assert_eq!(
        StereoRectification::new(&pose(turn, [f64::NAN, 0.0, 0.0])),
        Err(VioError::NonFiniteInput)
    );
}

#[test]
fn baseline_length_and_axis_are_preserved() {
    let rectification = StereoRectification::new(&pose([0.0; 3], [1e-9, 0.0, 0.0])).unwrap();
    assert_eq!(rectification.baseline(), 1e-9);
    assert_eq!(rectification.rect_from_left(), So3::identity());
}

#[test]
fn right_view_is_rotated_into_the_same_frame() {
    let turn = pose([0.0, 5.0_f64.to_radians(), 0.0], [0.1, 0.0, 0.0]);
    let rectification = StereoRectification::new(&turn).unwrap();
    let left = rectification.rect_from_left().matrix().into_rows();
    let right = rectification.rect_from_right().matrix().into_rows();
    let expected = turn.rot.matrix().into_rows();
    for i in 0..3 {
        for j in 0..3 {
            let identity = if i == j { 1.0 } else { 0.0 };
            assert!((left[i][j] - identity).abs() < 1e-15);
            assert!((right[i][j] - expected[i][j]).abs() < 1e-15);
        }
    }
}

// Returns the rectified pixels of a point given in the left camera frame.
fn views(left_from_right: &Se3<f64>, point: [f64; 3]) -> [[f64; 2]; 2] {
    let camera = Pinhole::new(400.0, 400.0, 320.0, 240.0).unwrap();
    let stereo = RectifiedStereo {
        left: camera,
        right: camera,
        rectified: camera,
        rotations: StereoRectification::new(left_from_right).unwrap(),
    };
    let point = Vec3::from_rows(point.map(|v| [v]));
    let in_right = left_from_right.inverse().unwrap().act(&point).unwrap();
    [
        stereo
            .rectify_left(&camera.project(&point).unwrap())
            .unwrap(),
        stereo
            .rectify_right(&camera.project(&in_right).unwrap())
            .unwrap(),
    ]
}

#[test]
fn verged_pair_has_equal_rows_and_positive_disparity() {
    let turn = pose([0.0, 5.0_f64.to_radians(), 0.0], [0.1, 0.0, 0.0]);
    let [left, right] = views(&turn, [0.3, -0.2, 2.0]);
    // The rectified frame equals the left frame: u = 400 x / z + 320.
    let row = 400.0 * -0.2 / 2.0 + 240.0;
    assert!((left[0] - (400.0 * 0.3 / 2.0 + 320.0)).abs() < 1e-9);
    assert!((left[1] - row).abs() < 1e-9 && (right[1] - row).abs() < 1e-9);
    assert!((left[0] - right[0] - 400.0 * 0.1 / 2.0).abs() < 1e-9);
}

#[test]
fn tilted_baseline_depth_survives_a_common_rig_rotation() {
    let relative = pose([0.02, 0.09, -0.05], [0.1, 0.01, 0.02]);
    let rig = pose([0.4, -0.7, 1.1], [3.0, -2.0, 5.0]);
    let left = rig;
    let right = rig.compose(&relative).unwrap();
    let moved = left.inverse().unwrap().compose(&right).unwrap();
    let point = Vec3::from_rows([[0.3], [-0.2], [2.0]]);
    let world = rig.act(&point).unwrap();
    let seen = left.inverse().unwrap().act(&world).unwrap().into_rows();
    let seen = seen.map(|[v]| v);
    // Rectified depth is the point projected on the rectified forward axis.
    let depth = |pose: &Se3<f64>, p: [f64; 3]| {
        let rotation = StereoRectification::new(pose).unwrap().rect_from_left();
        let z = rotation.matrix().into_rows()[2];
        z[0] * p[0] + z[1] * p[1] + z[2] * p[2]
    };
    let baseline = (0.1_f64 * 0.1 + 0.01 * 0.01 + 0.02 * 0.02).sqrt();
    let expected = depth(&relative, [0.3, -0.2, 2.0]);
    for (pose, p) in [(&relative, [0.3, -0.2, 2.0]), (&moved, seen)] {
        let [left, right] = views(pose, p);
        assert!((left[1] - right[1]).abs() < 1e-9);
        let measured = 400.0 * baseline / (left[0] - right[0]);
        assert!((measured - expected).abs() < 1e-9);
    }
}

#[test]
fn swapped_pair_is_rejected() {
    let turn = [0.0, 5.0_f64.to_radians(), 0.0];
    for (rotation, trans) in [
        ([0.0; 3], [-0.1, 0.0, 0.0]),
        (turn, [-0.1, 0.0, 0.0]),
        // There is no tolerance on the sign of x.
        ([0.0; 3], [-1e-9, 0.1, 0.0]),
    ] {
        let result = StereoRectification::new(&pose(rotation, trans));
        assert_eq!(result, Err(VioError::InvalidParameter), "{trans:?}");
    }
}

#[test]
fn vertical_pair_is_accepted_in_either_order() {
    for sign in [1.0, -1.0] {
        let pair = pose([0.0; 3], [0.0, sign * 0.1, 0.0]);
        let rectification = StereoRectification::new(&pair).unwrap();
        let rows = rectification.rect_from_left().matrix().into_rows();
        let expected = [[0.0, sign, 0.0], [-sign, 0.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(rows, expected);
    }
}

// Single precision counterpart of `views` for the point [0.3, -0.2, 2.0].
fn views_f32(rotation: [f32; 3], trans: [f32; 3]) -> [[f32; 2]; 2] {
    let [x, y, z] = rotation;
    let left_from_right = Se3 {
        rot: So3::exp(&Vec3::from_rows([[x], [y], [z]])).unwrap(),
        trans: Vec3::from_rows(trans.map(|v| [v])),
    };
    let camera = Pinhole::<f32>::new(400.0, 400.0, 320.0, 240.0).unwrap();
    let stereo = RectifiedStereo {
        left: camera,
        right: camera,
        rectified: camera,
        rotations: StereoRectification::new(&left_from_right).unwrap(),
    };
    let point = Vec3::from_rows([[0.3_f32], [-0.2], [2.0]]);
    let in_right = left_from_right.inverse().unwrap().act(&point).unwrap();
    [
        stereo
            .rectify_left(&camera.project(&point).unwrap())
            .unwrap(),
        stereo
            .rectify_right(&camera.project(&in_right).unwrap())
            .unwrap(),
    ]
}

#[test]
fn single_precision_verged_pair_keeps_rows_and_disparity() {
    let turn = [0.0, 5.0_f32.to_radians(), 0.0];
    let [left, right] = views_f32(turn, [0.1, 0.0, 0.0]);
    assert!((left[1] - 200.0).abs() < 0.01 && (right[1] - 200.0).abs() < 0.01);
    assert!((left[0] - 380.0).abs() < 0.01);
    assert!((left[0] - right[0] - 20.0).abs() < 0.01);
}

#[test]
fn single_precision_tilted_baseline_keeps_rows_and_depth() {
    let [left, right] = views_f32([0.02, 0.09, -0.05], [0.1, 0.01, 0.02]);
    assert!((left[1] - right[1]).abs() < 0.01);
    // The reference depth is computed in double precision.
    let relative = pose([0.02, 0.09, -0.05], [0.1, 0.01, 0.02]);
    let rectification = StereoRectification::new(&relative).unwrap();
    let z = rectification.rect_from_left().matrix().into_rows()[2];
    let expected = z[0] * 0.3 + z[1] * -0.2 + z[2] * 2.0;
    let baseline = (0.1_f64 * 0.1 + 0.01 * 0.01 + 0.02 * 0.02).sqrt();
    let measured = 400.0 * baseline / f64::from(left[0] - right[0]);
    assert!((measured - expected).abs() < 0.002, "{measured} {expected}");
}

#[test]
fn upside_down_right_camera_is_accepted_and_stays_upside_down() {
    let roll = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
    let pair = Se3 {
        rot: So3::from_matrix(Matrix::from_rows(roll)).unwrap(),
        trans: Vec3::from_rows([[1.0], [0.0], [0.0]]),
    };
    let rectification = StereoRectification::new(&pair).unwrap();
    assert_eq!(rectification.baseline(), 1.0);
    assert_eq!(rectification.rect_from_left(), So3::identity());
    assert_eq!(rectification.rect_from_right().matrix().into_rows(), roll);
    let ray = Vec3::from_rows([[0.1], [0.2], [1.0]]);
    let rectified = rectification.rect_from_right().act(&ray).unwrap();
    assert_eq!(rectified.into_rows(), [[-0.1], [-0.2], [1.0]]);
}

#[test]
fn nearly_parallel_baseline_is_refused_up_to_the_floor() {
    let refused = Err(VioError::InvalidParameter);
    // The floor in double precision is 2^-26.
    let double = |x: f64| StereoRectification::new(&pose([0.0; 3], [x, 0.0, 1.0]));
    assert_eq!(double(0.999 * 2.0_f64.powi(-26)), refused);
    assert!(double(1.001 * 2.0_f64.powi(-26)).is_ok());
    // The floor in single precision is 2^-11.5.
    let single = |x: f32| {
        StereoRectification::new(&Se3 {
            rot: So3::<f32>::identity(),
            trans: Vec3::from_rows([[x], [0.0], [1.0]]),
        })
    };
    assert_eq!(
        single(0.999 * 3.452_669_8e-4),
        Err(VioError::InvalidParameter)
    );
    assert!(single(1.001 * 3.452_669_8e-4).is_ok());
}

#[test]
fn opposed_optical_axes_are_refused_up_to_the_floor() {
    let refused = Err(VioError::InvalidParameter);
    // A turn of PI - d about x leaves a sum of the optical axes of length about d.
    let double = |d: f64| {
        let turn = [core::f64::consts::PI - d, 0.0, 0.0];
        StereoRectification::new(&pose(turn, [0.1, 0.0, 0.0]))
    };
    assert_eq!(double(0.0), refused);
    assert_eq!(double(0.99 * 2.0_f64.powi(-26)), refused);
    assert!(double(1.01 * 2.0_f64.powi(-26)).is_ok());
    let single = |d: f32| {
        let turn = Vec3::from_rows([[core::f32::consts::PI - d], [0.0], [0.0]]);
        StereoRectification::new(&Se3 {
            rot: So3::<f32>::exp(&turn).unwrap(),
            trans: Vec3::from_rows([[0.1], [0.0], [0.0]]),
        })
    };
    assert_eq!(single(0.0), Err(VioError::InvalidParameter));
    assert_eq!(
        single(0.99 * 3.452_669_8e-4),
        Err(VioError::InvalidParameter)
    );
    assert!(single(1.01 * 3.452_669_8e-4).is_ok());
}
