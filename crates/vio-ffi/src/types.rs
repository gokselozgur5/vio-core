use vio_backend::NavigationState;
use vio_math::{Matrix, Se3, So3, Vec3, VioError};

/// Initial body-to-world navigation state supplied by the caller.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VioInitOptions {
    /// Row-major body-to-world rotation matrix.
    pub rotation: [[f64; 3]; 3],
    /// Body origin in world coordinates, in meters.
    pub position: [f64; 3],
    /// World-frame velocity, in meters per second.
    pub velocity: [f64; 3],
    /// Body-frame gyroscope bias, in radians per second.
    pub gyro_bias: [f64; 3],
    /// Body-frame accelerometer bias, in meters per second squared.
    pub accel_bias: [f64; 3],
}

impl TryFrom<&VioInitOptions> for NavigationState<f64> {
    type Error = VioError;

    fn try_from(options: &VioInitOptions) -> Result<Self, Self::Error> {
        let vec3 = |values: [f64; 3]| Vec3::from_rows(values.map(|value| [value]));
        Ok(Self {
            pose: Se3 {
                rot: So3::from_matrix(Matrix::from_rows(options.rotation))?,
                trans: vec3(options.position),
            },
            velocity: vec3(options.velocity),
            gyro_bias: vec3(options.gyro_bias),
            accel_bias: vec3(options.accel_bias),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::VioInitOptions;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn initialization_options_have_c_layout() {
        let scalar = size_of::<f64>();
        assert_eq!(align_of::<VioInitOptions>(), align_of::<f64>());
        assert_eq!(size_of::<VioInitOptions>(), 21 * scalar);
        assert_eq!(offset_of!(VioInitOptions, rotation), 0);
        assert_eq!(offset_of!(VioInitOptions, position), 9 * scalar);
        assert_eq!(offset_of!(VioInitOptions, velocity), 12 * scalar);
        assert_eq!(offset_of!(VioInitOptions, gyro_bias), 15 * scalar);
        assert_eq!(offset_of!(VioInitOptions, accel_bias), 18 * scalar);
    }
}

/// Borrowed row-major 8-bit grayscale image.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VioGrayImageView {
    pub data: *const u8,
    pub len_bytes: usize,
    pub width: usize,
    pub height: usize,
    pub row_stride_bytes: usize,
}

/// One body-frame inertial measurement.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VioImuSample {
    pub timestamp_seconds: f64,
    pub gyro_rad_per_sec: [f64; 3],
    pub accel_m_per_sec2: [f64; 3],
}

/// Borrowed inertial samples with a byte stride between sample starts.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VioImuView {
    pub data: *const VioImuSample,
    pub len_bytes: usize,
    pub count: usize,
    pub sample_stride_bytes: usize,
}

impl VioImuSample {
    /// Returns whether the timestamp and all measurement components are finite.
    pub fn is_finite(&self) -> bool {
        self.timestamp_seconds.is_finite()
            && self.gyro_rad_per_sec.iter().all(|value| value.is_finite())
            && self.accel_m_per_sec2.iter().all(|value| value.is_finite())
    }
}
