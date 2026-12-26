use vio_backend::{
    FrameHandle, InverseDepthLandmark, KeyframeWindow, LandmarkHandle, LandmarkWindow,
    NavigationState, TrackError, TrackIndex,
};
use vio_math::{Se3, Vec3};

type Index = TrackIndex<3, 2>;
type Edge = (FrameHandle, LandmarkHandle);

const STATE: fn() -> NavigationState = || NavigationState {
    pose: Se3::identity(),
    velocity: Vec3::zeros(),
    gyro_bias: Vec3::zeros(),
    accel_bias: Vec3::zeros(),
};

fn landmarks() -> [LandmarkHandle; 2] {
    let landmark = InverseDepthLandmark::new([0.0, 0.0], 1.0).unwrap();
    let mut window = LandmarkWindow::<2>::new();
    [(); 2].map(|()| window.insert(landmark).unwrap())
}

#[test]
fn removing_a_middle_frame_matches_a_full_scan() {
    let mut window = KeyframeWindow::<3>::new();
    let [a, b, c] = [(); 3].map(|()| window.insert(STATE()).unwrap());
    let [l0, l1] = landmarks();
    let inserted: [Edge; 5] = [(a, l0), (b, l0), (c, l0), (b, l1), (c, l1)];
    let mut index = Index::new();
    for (frame, landmark) in inserted {
        index.insert(frame, landmark).unwrap();
    }

    index.remove_frame(b).unwrap();

    let mut survivors = inserted.iter().filter(|edge| edge.0 != b);
    for frame in [a, c] {
        for landmark in index.observations(frame).unwrap() {
            assert_eq!(survivors.next(), Some(&(frame, landmark)));
        }
    }
    assert_eq!(survivors.next(), None);
    assert_eq!(index.len(), 3);
    assert!(index.observations(c).unwrap().eq([l0, l1]));
}

#[test]
fn duplicates_and_stale_frames_are_rejected() {
    let mut window = KeyframeWindow::<3>::new();
    let [a, b] = [(); 2].map(|()| window.insert(STATE()).unwrap());
    let [l0, l1] = landmarks();
    let mut index = Index::new();
    index.insert(a, l0).unwrap();
    assert_eq!(index.insert(a, l0), Err(TrackError::Duplicate));
    assert_eq!(index.len(), 1);

    index.insert(b, l1).unwrap();
    window.remove(b).unwrap();
    index.remove_frame(b).unwrap();
    let reused = window.insert(STATE()).unwrap();
    assert_eq!(index.observations(reused).unwrap().count(), 0);
    assert_eq!(index.insert(b, l1), Err(TrackError::StaleHandle));
    assert!(matches!(
        index.observations(b),
        Err(TrackError::StaleHandle)
    ));
    assert_eq!(index.remove_frame(b), Err(TrackError::StaleHandle));
    index.insert(reused, l0).unwrap();
    assert!(index.observations(reused).unwrap().eq([l0]));
    assert_eq!(index.len(), 2);
}

#[test]
fn removing_a_landmark_frees_its_entries() {
    let mut window = KeyframeWindow::<3>::new();
    let [a, b] = [(); 2].map(|()| window.insert(STATE()).unwrap());
    let point = InverseDepthLandmark::new([0.0, 0.0], 1.0).unwrap();
    let mut points = LandmarkWindow::<2>::new();
    let [l0, l1] = [(); 2].map(|()| points.insert(point).unwrap());
    let mut index = Index::new();
    for (frame, landmark) in [(a, l0), (a, l1), (b, l0)] {
        index.insert(frame, landmark).unwrap();
    }
    let mut tight = TrackIndex::<1, 1>::new();
    tight.insert(a, l0).unwrap();

    points.remove(l0).unwrap();
    assert_eq!(index.remove_landmark(l0), 2);
    assert!(index.observations(a).unwrap().eq([l1]));
    assert_eq!(index.observations(b).unwrap().count(), 0);
    assert_eq!(index.len(), 1);

    let reused = points.insert(point).unwrap();
    index.insert(a, reused).unwrap();
    assert!(index.observations(a).unwrap().eq([l1, reused]));
    assert_eq!(index.remove_landmark(l0), 0);
    assert!(index.observations(a).unwrap().eq([l1, reused]));

    assert_eq!(tight.remove_landmark(l0), 1);
    assert_eq!(tight.insert(a, reused), Ok(()));
}

#[test]
fn a_newer_frame_replaces_the_old_row() {
    let mut window = KeyframeWindow::<3>::new();
    let [_, b] = [(); 2].map(|()| window.insert(STATE()).unwrap());
    let [l0, l1] = landmarks();
    let mut index = Index::new();
    index.insert(b, l0).unwrap();

    window.remove(b).unwrap();
    let reused = window.insert(STATE()).unwrap();
    assert_eq!(index.observations(reused).unwrap().count(), 0);
    index.insert(reused, l1).unwrap();
    assert!(index.observations(reused).unwrap().eq([l1]));
    assert_eq!(index.len(), 1);
    assert_eq!(index.insert(b, l0), Err(TrackError::StaleHandle));
}
