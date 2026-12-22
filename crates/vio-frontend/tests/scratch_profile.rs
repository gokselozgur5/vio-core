use std::time::Instant;

use vio_frontend::pyramid::{build_pyramid, pyramid_len, GrayImage, PyramidError};

const MAX: (usize, usize) = (752, 480);
const LEVELS: usize = 3;

#[test]
fn scratch_high_water_by_level() {
    const FRAMES: [(usize, usize); 3] = [(375, 239), MAX, (320, 241)];
    let setup = Instant::now();
    let input = vec![7; MAX.0 * MAX.1];
    let mut scratch = vec![0; pyramid_len(MAX, LEVELS).unwrap()];
    let capacity = scratch.capacity();
    let storage_start = scratch.as_ptr() as usize;
    let setup_time = setup.elapsed();
    let mut peaks = [0; LEVELS];
    let mut samples = Vec::new();
    let mut live_samples = Vec::new();
    for size in FRAMES {
        scratch.fill(0);
        let image = GrayImage::new(&input, size, size.0).unwrap();
        let start = Instant::now();
        let levels = build_pyramid(image, LEVELS, &mut scratch).unwrap();
        samples.push(start.elapsed());
        let mut live_bytes = 0;
        for (level, image) in levels.enumerate() {
            let (width, height) = image.size();
            assert_eq!(
                image.row(0).unwrap().as_ptr() as usize,
                storage_start + live_bytes
            );
            let bytes = width * height;
            peaks[level] = peaks[level].max(bytes);
            live_bytes += bytes;
        }
        assert_eq!(live_bytes, pyramid_len(size, LEVELS).unwrap());
        live_samples.push(live_bytes);
        assert_eq!(scratch.capacity(), capacity);
        assert!(scratch[..live_bytes].iter().all(|&byte| byte == 7));
        assert!(scratch[live_bytes..].iter().all(|&byte| byte == 0));
    }
    assert_eq!(peaks, [360_960, 90_240, 22_560]);
    assert_eq!(live_samples, [117_825, 473_760, 101_360]);
    println!(
        "target={}-{} debug_assertions={} rustflags={:?} setup={setup_time:?}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        cfg!(debug_assertions),
        option_env!("CARGO_ENCODED_RUSTFLAGS")
    );
    println!("frames={FRAMES:?} build_times={samples:?} live_bytes={live_samples:?} level_peak_bytes={peaks:?} reusable_capacity={capacity}");
}

#[test]
fn oversized_frame_is_reported_without_using_more_scratch() {
    let mut scratch = vec![91; pyramid_len(MAX, LEVELS).unwrap()];
    let capacity = scratch.capacity();
    for size in [(MAX.0 + 1, MAX.1), (MAX.0, MAX.1 + 1)] {
        let input = vec![7; size.0 * size.1];
        let image = GrayImage::new(&input, size, size.0).unwrap();
        let result = build_pyramid(image, LEVELS, &mut scratch).err();
        assert_eq!(result, Some(PyramidError::OutputTooShort));
        assert_eq!(scratch.capacity(), capacity);
        assert!(scratch.iter().all(|&byte| byte == 91));
        println!("rejected_frame={size:?} reason={result:?}");
    }
}
