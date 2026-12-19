#![deny(unsafe_op_in_unsafe_fn)]

mod handle;
pub use handle::VioEstimator;

mod abi;
mod status;
pub use abi::{
    vio_estimator_create, vio_estimator_destroy, vio_estimator_initialize, vio_estimator_reset,
};
pub use status::VioStatus;

mod types;
pub use types::{VioGrayImageView, VioImuSample, VioImuView, VioInitOptions};

mod buffers;
mod image;
pub use image::vio_gray_image_read;
mod imu;
pub use imu::vio_imu_read;
