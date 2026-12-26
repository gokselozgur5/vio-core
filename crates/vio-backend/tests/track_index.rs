use vio_backend::{
    FrameHandle, InverseDepthLandmark, KeyframeWindow, LandmarkHandle, LandmarkWindow,
    NavigationState, TrackIndex,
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
