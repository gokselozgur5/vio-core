use crate::abi::{check_pointer, guard};
use crate::buffers::fits_span;
#[cfg(feature = "panic-injection")]
use crate::inject::{fire_if_armed, InjectSite};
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
        #[cfg(feature = "panic-injection")]
        fire_if_armed(InjectSite::ImuRead);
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
        timestamp_ns: 1_250_000_000,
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

        let mut pair = Pair {
            first: SAMPLE,
            gap: MaybeUninit::uninit(),
            last: VioImuSample {
                timestamp_ns: 4_500_000_000,
                gyro_rad_per_sec: [7., 8., 9.],
                accel_m_per_sec2: [10., 11., 12.],
            },
        };
        let mut view = VioImuView {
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
            assert_eq!(vio_imu_read(&view, 1, &mut out), VioStatus::Ok);
            assert_eq!(out, pair.last);
        }

        let previous = out;
        pair.last.accel_m_per_sec2[1] = f64::NAN;
        view.data = (&raw const pair).cast();
        // SAFETY: The updated pair is live and initialized at the selected sample.
        unsafe {
            assert_eq!(vio_imu_read(&view, 1, &mut out), VioStatus::NonFiniteInput);
        }
        assert_eq!(out, previous);
    }

    #[test]
    fn rejects_misaligned_and_invalid_sample_spans() {
        let storage = MaybeUninit::<VioImuSample>::uninit();
        let sample_bytes = SAMPLE;
        let size = size_of::<VioImuSample>();
        let unaligned = (&raw const sample_bytes)
            .cast::<u8>()
            .wrapping_add(1)
            .cast();
        let mut view = VioImuView {
            data: unaligned,
            len_bytes: size,
            count: 1,
            sample_stride_bytes: size,
        };
        let mut out = SAMPLE;
        // SAFETY: The descriptor and output are live. Rejected inputs never
        // access the payload, including the pointer into the unaligned bytes.
        unsafe {
            assert_eq!(
                vio_imu_read(&view, 0, &mut out),
                VioStatus::MisalignedPointer
            );
            view.data = std::ptr::null();
            assert_eq!(vio_imu_read(&view, 0, &mut out), VioStatus::NullPointer);
            view.data = storage.as_ptr();
            let huge_stride =
                (isize::MAX as usize + 1).next_multiple_of(align_of::<VioImuSample>());
            for (index, count, stride, len) in [
                (0, 1, size, size - 1),
                (0, 1, size + 1, size),
                (0, 1, size - 1, size),
                (1, 1, size, size),
                (0, 0, size, size),
                (0, 2, huge_stride, usize::MAX),
                (0, usize::MAX, size, usize::MAX),
            ] {
                view.count = count;
                view.sample_stride_bytes = stride;
                view.len_bytes = len;
                assert_eq!(
                    vio_imu_read(&view, index, &mut out),
                    VioStatus::InvalidParameter
                );
            }
        }
        assert_eq!(out, SAMPLE);
    }
}
