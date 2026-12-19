use crate::abi::{check_pointer, guard};
use crate::buffers::fits_span;
use crate::{VioImuSample, VioImuView, VioStatus};
use std::mem::{align_of, size_of};
/// Reads one inertial sample and checks that its measurements are finite.
///
/// # Safety
/// Aligned, non-null descriptors must be readable and initialized. For valid
/// metadata, the required extent must lie in one live allocation and the
/// selected sample's fields must be initialized. Inputs must remain immutable
/// during the call. An aligned, non-null output must be writable, exclusive,
/// and disjoint from all input storage.
#[no_mangle]
pub unsafe extern "C" fn vio_imu_read(
    view: *const VioImuView,
    index: usize,
    out: *mut VioImuSample,
) -> VioStatus {
    guard(|| {
        if let Err(status) = check_pointer(view).and_then(|()| check_pointer(out)) {
            return status;
        }
        // SAFETY: The checked descriptor is initialized and readable by contract.
        let view = unsafe { view.read() };
        if let Err(status) = check_pointer(view.data) {
            return status;
        }
        let stride = view.sample_stride_bytes;
        let size = size_of::<VioImuSample>();
        let aligned_stride = stride.is_multiple_of(align_of::<VioImuSample>());
        if index >= view.count || stride < size || !aligned_stride {
            return VioStatus::InvalidParameter;
        }
        let data = view.data.cast();
        if !fits_span(data, view.len_bytes, view.count - 1, stride, size) {
            return VioStatus::InvalidParameter;
        }
        // SAFETY: The checked extent and stride bound and align the sample.
        // Its fields are initialized by contract. A typed read allows padding.
        let sample = unsafe { view.data.byte_add(index * stride).read() };
        if !sample.is_finite() {
            return VioStatus::NonFiniteInput;
        }
        // SAFETY: The checked output is writable and exclusive by contract.
        unsafe { out.write(sample) };
        VioStatus::Ok
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::MaybeUninit;

    const SAMPLE: VioImuSample = VioImuSample {
        timestamp_seconds: 1.25,
        gyro_rad_per_sec: [1., 2., 3.],
        accel_m_per_sec2: [4., 5., 6.],
    };

    #[test]
    fn reads_strided_samples_and_preserves_output_on_nonfinite_input() {
        #[repr(C)]
        struct Pair {
            first: VioImuSample,
            gap: MaybeUninit<VioImuSample>,
            last: VioImuSample,
        }

        let pair = Pair {
            first: SAMPLE,
            gap: MaybeUninit::uninit(),
            last: VioImuSample {
                accel_m_per_sec2: [0., f64::NAN, 0.],
                ..SAMPLE
            },
        };
        let view = VioImuView {
            data: (&raw const pair).cast(),
            len_bytes: size_of::<Pair>(),
            count: 2,
            sample_stride_bytes: 2 * size_of::<VioImuSample>(),
        };
        let mut out = pair.last;
        // SAFETY: Both sample fields are initialized and output is disjoint.
        unsafe {
            assert_eq!(vio_imu_read(&view, 0, &mut out), VioStatus::Ok);
            assert_eq!(out, SAMPLE);
            assert_eq!(vio_imu_read(&view, 1, &mut out), VioStatus::NonFiniteInput);
            assert_eq!(out, SAMPLE);
        }
    }
}
