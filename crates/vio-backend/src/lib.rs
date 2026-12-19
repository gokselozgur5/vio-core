#![no_std]
#![forbid(unsafe_code)]

mod state;

pub use state::NavigationState;

mod keyframe;
mod window;
pub use keyframe::FrameHandle;
pub use window::{KeyframeWindow, WindowError};

mod update;

mod loss;
pub use loss::RobustLoss;

mod robust;
pub use robust::robustify;

mod normal;
pub use normal::NormalEquations;

mod landmark;
pub use landmark::InverseDepthLandmark;

mod projection;
mod visual;
