use vio_camera::{
    fill_undistort_map, CameraModel, DoubleSphere, KannalaBrandt, Pinhole, RemapSample,
    UndistortMap,
};
use vio_math::VioError;

const WIDTH: usize = 9;
const HEIGHT: usize = 7;

fn dest() -> Pinhole<f64> {
    Pinhole::new(8.0, 8.0, 4.0, 3.0).unwrap()
}
fn kb() -> KannalaBrandt<f64> {
    KannalaBrandt::new([8.0, 8.0, 4.0, 3.0], [0.01, -0.002, 0.0, 0.0], 1.2).unwrap()
}
fn ds() -> DoubleSphere<f64> {
    DoubleSphere::new([8.0, 8.0, 4.0, 3.0], -0.2, 0.6).unwrap()
}
fn independent<S: CameraModel<f64>>(source: &S, column: usize, row: usize) -> RemapSample<f64> {
    let Ok(ray) = dest().unproject(&[column as f64, row as f64]) else {
        return RemapSample::invalid();
    };
    match source.project(&ray) {
        Ok(source)
            if source.into_iter().all(f64::is_finite)
                && (0.0..=8.0).contains(&source[0])
                && (0.0..=6.0).contains(&source[1]) =>
        {
            RemapSample {
                source,
                valid: true,
            }
        }
        _ => RemapSample::invalid(),
    }
}
fn filled<S: CameraModel<f64>>(source: &S) -> [RemapSample<f64>; WIDTH * HEIGHT] {
    let mut table = [RemapSample::invalid(); WIDTH * HEIGHT];
    fill_undistort_map(source, &dest(), WIDTH, HEIGHT, &mut table).unwrap();
    table
}
#[test]
fn selected_entries_match_independent_unproject_and_reproject() {
    assert_selected(&kb());
    assert_selected(&ds());
}
fn assert_selected<S: CameraModel<f64>>(source: &S) {
    let table = filled(source);
    for (column, row) in [(0, 0), (4, 3), (8, 6), (2, 5), (7, 1)] {
        let expected = independent(source, column, row);
        let actual = table[row * WIDTH + column];
        assert_eq!(actual.valid, expected.valid);
        if expected.valid {
            for (got, want) in actual.source.into_iter().zip(expected.source) {
                assert!((got - want).abs() <= 1e-12, "{got} vs {want}");
            }
        }
    }
}
#[test]
fn invalid_sources_stay_outside_interpolation_support() {
    let table = filled(&ds());
    assert!(!table[0].valid);
    assert_eq!(table[0], RemapSample::invalid());
    let map = UndistortMap::new(WIDTH, HEIGHT, &table).unwrap();
    assert_eq!(
        map.interpolate([0.0, 0.0]),
        Err(VioError::InvalidProjection)
    );
    assert_eq!(
        map.interpolate([0.25, 1.25]),
        Err(VioError::InvalidProjection)
    );
    let interior = map.interpolate([4.25, 3.25]).unwrap();
    assert!(interior.into_iter().all(f64::is_finite));
    let wide = Pinhole::new(3.0, 3.0, 4.0, 3.0).unwrap();
    let mut kb_table = [RemapSample::invalid(); WIDTH * HEIGHT];
    fill_undistort_map(&kb(), &wide, WIDTH, HEIGHT, &mut kb_table).unwrap();
    assert!(kb_table.iter().any(|sample| !sample.valid));
    assert!(kb_table
        .iter()
        .filter(|sample| !sample.valid)
        .all(|sample| { *sample == RemapSample::invalid() }));
    let kb_map = UndistortMap::new(WIDTH, HEIGHT, &kb_table).unwrap();
    assert_eq!(
        kb_map.interpolate([0.0, 0.0]),
        Err(VioError::InvalidProjection)
    );
}
