#![no_std]
#![forbid(unsafe_code)]

mod state;

pub use state::{NavigationState, KEYFRAME_STATE_DIM};

mod keyframe;
mod window;
pub use keyframe::FrameHandle;
pub use window::{KeyframeWindow, WindowError};

mod update;

mod loss;
pub use loss::RobustLoss;

mod robust;
pub use robust::robustify;

mod depth;
pub use depth::DepthNormalBlock;
pub mod elim_adjacency;
mod normal;
mod schur;
pub use normal::NormalEquations;

mod landmark;
pub use landmark::InverseDepthLandmark;
mod landmark_window;
pub use landmark_window::{LandmarkError, LandmarkHandle, LandmarkWindow};
mod reanchor;
pub use reanchor::{reanchor, Reanchor};

mod frozen;
pub use frozen::FrozenReprojection;

mod linearize;
mod projection;
mod visual;
pub use linearize::ReprojectionLinearization;

mod whitening;

mod inertial;
pub use inertial::InertialFactor;

mod imu;

mod initialization;
pub use initialization::{StationaryError, StationaryThresholds};

mod gravity;

mod stationary;
pub use stationary::{initialize_stationary, StationaryEstimate};

mod dynamic;
pub use dynamic::{initialize_dynamic, DynamicError, DynamicEstimate, DynamicInterval};

mod handover;
pub use handover::{HandoverError, InitializationEvent, InitializationHandover};
mod alignment;
mod scale;
mod velocity;

mod lm;
pub use lm::{LmError, LmOptions, LmStop, LmTrial};

mod state_scale;
mod step;

mod damping;
mod optimizer;

mod fej;
mod prior;
pub use prior::DensePrior;
mod conditioning;
mod marginalize;

mod depth_cov;
pub use depth_cov::{stereo_depth_uncertainty, DepthUncertainty};
mod track_index;
pub use track_index::{TrackError, TrackIndex};
