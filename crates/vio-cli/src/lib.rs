#![forbid(unsafe_code)]

mod align;
mod ate;
mod events;
mod input;
mod output;

mod replay;
mod rpe;

pub use align::{align_rigid, AlignError};
pub use ate::{absolute_trajectory_error, AteError, AteReport};
pub use rpe::{relative_pose_error, RpeError, RpeReport};
pub use events::{validate_timeline, Frame, ReplayError};
pub use input::{parse_frame, parse_imu, FrameRecord, RecordError};
pub use output::write_poses;
pub use replay::{replay, TimedPose};
