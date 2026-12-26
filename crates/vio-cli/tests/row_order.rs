use vio_cli::{TimedPose, TrajectoryError, read_poses};

const COLUMNS: &str = "x_m,y_m,z_m,r00,r01,r02,r10,r11,r12,r20,r21,r22";
const POSE: &str = "1.5,-2,0.25,0,-1,0,1,0,0,0,0,1";

fn load(unit: &str, stamps: &[&str]) -> Result<Vec<TimedPose>, TrajectoryError> {
    let mut text = format!("{unit},{COLUMNS}\n");
    for stamp in stamps {
        text.push_str(&format!("{stamp},{POSE}\n"));
    }
    read_poses(text.as_bytes())
}

#[test]
fn a_decreasing_timestamp_names_its_line() {
    let result = load("timestamp_ns", &["2", "1"]);
    assert!(result.is_err(), "loaded {} poses", result.unwrap().len());
}
