#![forbid(unsafe_code)]

mod align;
mod ate;
mod dataset_audit;
mod drift;
mod euroc;
mod evaluate;
mod events;
mod gap_interp;
mod input;
mod metrics;
mod output;

mod replay;
mod report_compare;
mod rpe;
mod stamp_pairs;
mod stream;
mod stream_window;
mod trajectory_file;
mod truth_mask;
mod tum_vi;

pub use align::{align_heading, align_rigid, align_similarity, AlignError};
pub use ate::{absolute_trajectory_error, AteAlignment, AteError, AtePercentiles, AteReport};
pub use dataset_audit::{
    audit_streams, require_clean_streams, DatasetAuditError, DatasetAuditReport,
};
pub use drift::{distance_drift, DriftError, DriftReport};
pub use euroc::{
    load_euroc, CameraCalibration, EurocError, EurocSequence, ImageRecord, StereoView,
};
pub use evaluate::{evaluate_tracks, EvaluateError};
pub use events::{validate_timeline, Frame, ReplayError};
pub use gap_interp::interpolate_ground_truth;
pub use input::{parse_frame, parse_imu, FrameRecord, RecordError};
pub use metrics::{
    read_metrics_csv, validate_metrics, write_metrics_csv, write_metrics_json, Alignment,
    MetricsError, SequenceMetrics,
};
pub use output::write_poses;
pub use replay::{replay, TimedPose};
pub use report_compare::{
    compare_reports, CompareError, ReportComparison, ReportSide, SequenceChange,
};
pub use rpe::{relative_pose_error, relative_pose_error_within_islands, RpeError, RpeReport};
pub use stamp_pairs::{associate_stamps, StampPairError, StampPairReport};
pub use stream::{replay_stream, StreamError, StreamReplay};
pub use trajectory_file::{read_poses, TrajectoryError};
pub use truth_mask::{mask_by_truth, TruthMaskError, TruthMaskReport};
pub use tum_vi::{load_tum_vi, FisheyeCalibration, TumViError, TumViImage, TumViSequence};
