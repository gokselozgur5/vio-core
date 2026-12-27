#![deny(unsafe_op_in_unsafe_fn)]

mod handle;
pub use handle::VioEstimator;

#[cfg(not(feature = "panic-injection"))]
/// ```compile_fail
/// use vio_ffi::arm_injected_panic;
/// ```
mod no_injection_hook {}

#[cfg(feature = "panic-injection")]
mod inject;
#[cfg(feature = "panic-injection")]
#[doc(hidden)]
pub use inject::{arm_injected_panic, InjectSite};

mod abi;
mod error;
mod status;
pub use abi::{
    vio_estimator_create, vio_estimator_destroy, vio_estimator_initialize, vio_estimator_reset,
};
pub use error::vio_error_description;
pub use status::VioStatus;

mod version;
pub use version::{vio_abi_check_version, vio_abi_version};

mod types;
pub use types::{VioGrayImageView, VioImuSample, VioImuView, VioInitOptions};

mod buffers;
mod image;
pub use image::vio_gray_image_read;
mod imu;
pub use imu::vio_imu_read;
