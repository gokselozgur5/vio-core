use vio_camera::StereoRectification;
use vio_math::{Se3, So3, Vec3, VioError};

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
