#ifndef VIO_H
#define VIO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VioEstimator VioEstimator;
typedef int32_t VioStatus;
enum {
    VIO_OK = 0,
    VIO_NULL_POINTER = 1,
    VIO_MISALIGNED_POINTER = 2,
    VIO_NON_FINITE_INPUT = 3,
    VIO_INVALID_PARAMETER = 4,
    VIO_PANIC = 5
};

/* Status-returning entry points catch unwinding panics and return VIO_PANIC
 * so that no unwind crosses the ABI. Hosts must be built with panic=unwind for that
 * status to be observable. Targets built with panic=abort terminate the
 * process on panic and never return VIO_PANIC. */

#define VIO_ABI_VERSION UINT32_C(1)

/* Query the loaded library or check the caller's revision before creating a
 * handle. The query returns zero on a caught unwind. The check returns VIO_OK
 * for a matching revision and VIO_INVALID_PARAMETER for a mismatch. */
uint32_t vio_abi_version(void);
VioStatus vio_abi_check_version(uint32_t caller_revision);

typedef struct {
    double rotation[3][3]; /* Row-major body-to-world proper rotation. */
    double position[3];    /* Body origin in world coordinates, meters. */
    double velocity[3];    /* World-frame velocity, meters per second. */
    double gyro_bias[3];   /* Body-frame angular rate bias, radians per second. */
    double accel_bias[3];  /* Body-frame acceleration bias, meters per second squared. */
} VioInitOptions;

/* Serialize all calls on a handle. Aligned, non-null handles must be live.
 * Create writes one owning pointer on success. Output storage must be writable
 * and exclusive for the call. Release that handle exactly once with destroy. */
VioStatus vio_estimator_create(VioEstimator **out);

/* Options must be readable and immutable during the call and disjoint from the
 * handle allocation. Success replaces the initial frame. Failure preserves it. */
VioStatus vio_estimator_initialize(VioEstimator *handle, const VioInitOptions *options);

/* Clear the initial frame. Valid even when the estimator is already empty. */
VioStatus vio_estimator_reset(VioEstimator *handle);

/* Consume the handle, including when destruction returns VIO_PANIC. */
VioStatus vio_estimator_destroy(VioEstimator *handle);

typedef struct {
    const uint8_t *data;
    size_t len_bytes;
    size_t width;
    size_t height;
    size_t row_stride_bytes;
} VioGrayImageView;

typedef struct {
    double timestamp_seconds;
    double gyro_rad_per_sec[3];
    double accel_m_per_sec2[3];
} VioImuSample;

typedef struct {
    const VioImuSample *data;
    size_t len_bytes;
    size_t count;
    size_t sample_stride_bytes;
} VioImuView;

/* Descriptors and inputs must remain readable and immutable for the call.
 * For valid metadata, the required extent must lie in one live allocation,
 * with the requested pixel or sample fields initialized. The extent ends at
 * the last row's pixels or the last sample. Trailing padding is optional.
 * Output must be writable, exclusive, and disjoint from input storage.
 * The functions preserve output on failure. Indices are zero-based. */
VioStatus vio_gray_image_read(const VioGrayImageView *view, size_t x, size_t y, uint8_t *out);

/* The sample stride must be at least sizeof(VioImuSample) and a multiple of
 * its alignment. The returned sample's timestamp and measurements must be finite. */
VioStatus vio_imu_read(const VioImuView *view, size_t index, VioImuSample *out);

/* required is writable and disjoint from out. Length includes the NUL.
 * Zero capacity permits NULL out. Otherwise out is writable for capacity bytes.
 * Insufficient capacity reports the length and leaves out untouched. */
VioStatus vio_error_description(VioStatus status, char *out, size_t capacity, size_t *required);

#ifdef __cplusplus
}
#endif

#endif
