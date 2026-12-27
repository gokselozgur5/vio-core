use vio_camera::{
    fill_undistort_map, CameraModel, DoubleSphere, KannalaBrandt, Pinhole, RemapSample,
    UndistortMap,
};
use vio_math::VioError;

const WIDTH: usize = 9;
const HEIGHT: usize = 7;
const SOURCE_SIZE: [usize; 2] = [9, 7];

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
                && (0.0..=(SOURCE_SIZE[0] - 1) as f64).contains(&source[0])
                && (0.0..=(SOURCE_SIZE[1] - 1) as f64).contains(&source[1]) =>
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
    fill_undistort_map(source, &dest(), SOURCE_SIZE, WIDTH, HEIGHT, &mut table).unwrap();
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
    fill_undistort_map(&kb(), &wide, SOURCE_SIZE, WIDTH, HEIGHT, &mut kb_table).unwrap();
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

fn shifted(cx: f64, cy: f64) -> Pinhole<f64> {
    Pinhole::new(8.0, 8.0, cx, cy).unwrap()
}
#[test]
fn smaller_destination_keeps_sources_inside_the_source_image() {
    let mut table = [RemapSample::invalid(); 5 * 4];
    let (source, dest) = (shifted(6.5, 5.0), shifted(2.0, 1.5));
    fill_undistort_map(&source, &dest, [16, 12], 5, 4, &mut table).unwrap();
    assert!(table.iter().all(|sample| sample.valid));
}
#[test]
fn larger_destination_rejects_sources_outside_the_source_image() {
    let mut table = [RemapSample::invalid(); WIDTH * HEIGHT];
    let source = shifted(3.5, 2.5);
    fill_undistort_map(&source, &dest(), [5, 4], WIDTH, HEIGHT, &mut table).unwrap();
    for (index, sample) in table.iter().enumerate() {
        let (column, row) = (index % WIDTH, index / WIDTH);
        let inside = (1..=4).contains(&column) && (1..=3).contains(&row);
        assert_eq!(sample.valid, inside, "column {column} row {row}");
    }
}
#[test]
fn empty_source_image_is_rejected() {
    let mut table = [RemapSample::invalid(); WIDTH * HEIGHT];
    for size in [[0, 7], [9, 0]] {
        let result = fill_undistort_map(&ds(), &dest(), size, WIDTH, HEIGHT, &mut table);
        assert_eq!(result, Err(VioError::InvalidParameter));
    }
}
#[test]
fn huge_coordinates_are_rejected_without_overflow() {
    let narrow = [RemapSample::<f32>::invalid(); 4];
    let wide = [RemapSample::<f64>::invalid(); 4];
    let narrow = UndistortMap::new(2, 2, &narrow).unwrap();
    let wide = UndistortMap::new(2, 2, &wide).unwrap();
    for point in [[1e30, 0.0], [0.0, 1e30]] {
        let result = narrow.interpolate(point);
        assert_eq!(result, Err(VioError::InvalidProjection));
    }
    for point in [[1e30, 0.0], [0.0, 1e30]] {
        let result = wide.interpolate(point);
        assert_eq!(result, Err(VioError::InvalidProjection));
    }
}

#[test]
fn same_camera_keeps_every_border_pixel() {
    let table = filled(&dest());
    for (index, sample) in table.iter().enumerate() {
        let (column, row) = (index % WIDTH, index / WIDTH);
        assert!(sample.valid, "column {column} row {row}");
        let [x, y] = sample.source;
        assert!((0.0..=8.0).contains(&x) && (0.0..=6.0).contains(&y));
        assert!((x - column as f64).abs() <= 1e-12);
        assert!((y - row as f64).abs() <= 1e-12);
    }
    let outside = filled(&shifted(4.0 - 1e-6, 3.0));
    assert!(outside.iter().step_by(WIDTH).all(|sample| !sample.valid));
}
